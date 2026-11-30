import sys
import os
import shutil
import warnings
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import datetime
import time

try:
    import setuptools
    import distutils
    if not hasattr(distutils, 'version'):
        import distutils.version as version_module
        distutils.version = version_module
except:
    pass

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
    print("TensorBoard available")
except Exception as e:
    print(f"TensorBoard import warning: {e}")
    TENSORBOARD_AVAILABLE = False
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            self.log_dir = kwargs.get('log_dir', 'runs')
            print(f"Virtual TensorBoard writer created at: {self.log_dir}")
        def add_scalar(self, tag, scalar_value, global_step=None): pass
        def close(self): pass
        def flush(self): pass

try:
    from tokenizer.mof_tokenizer import MOFTokenizer
    from model.transformer import TransformerPretrain
    from model.cgcnn_pretrain import CrystalGraphConvNet
    from dataset.dataset_multiview import CIFData, collate_pool, get_train_val_test_loader
    from loss.barlow_twins import BarlowTwinsLoss
    CUSTOM_MODULES_AVAILABLE = True
    print("Custom modules imported successfully")
except ImportError as e:
    print(f"Custom modules import failed: {e}")
    CUSTOM_MODULES_AVAILABLE = False
    sys.exit(1)

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("tqdm not installed, using simple progress display")

warnings.filterwarnings("ignore")

def _save_config_file(model_checkpoints_folder):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copyfile('./config_multiview.yaml', 
                   os.path.join(model_checkpoints_folder, 'config_multiview.yaml'))
        print(f"Config file saved to: {model_checkpoints_folder}")

class HardwareMonitor:
    @staticmethod
    def print_system_info():
        print("\n" + "="*80)
        print("Hardware configuration information")
        print("="*80)
        cpu_count = os.cpu_count()
        print(f"CPU logical processors: {cpu_count}")
        try:
            import psutil
            memory = psutil.virtual_memory()
            print(f"Total memory: {memory.total / (1024**3):.1f} GB")
            print(f"Used memory: {memory.used / (1024**3):.1f} GB ({memory.percent}%)")
        except:
            print("Memory info: unavailable (install psutil for details)")
        if torch.cuda.is_available():
            print(f"\nCUDA device count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  Compute capability: {props.major}.{props.minor}")
                print(f"  Total memory: {props.total_memory / (1024**3):.1f} GB")
        else:
            print("\nGPU: No CUDA device detected")
        print("="*80 + "\n")
    
    @staticmethod
    def monitor_gpu_memory():
        if torch.cuda.is_available():
            info = {}
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / (1024**3)
                cached = torch.cuda.memory_reserved(i) / (1024**3)
                info[f'gpu_{i}_allocated'] = allocated
                info[f'gpu_{i}_cached'] = cached
            return info
        return {}

class SingleGPUTrainer:
    def __init__(self, config):
        self.config = config
        
        if not CUSTOM_MODULES_AVAILABLE:
            print("Error: custom modules unavailable")
            sys.exit(1)
        
        HardwareMonitor.print_system_info()
        self.device = self._setup_device()
        self._init_tensorboard()
        self._init_data_loaders()
        self._init_loss_function()
        
        self.mask_ratio = config.get('mask_ratio', 0.0)
        if self.mask_ratio > 0:
            print(f"Text view random mask ratio: {self.mask_ratio}")
        self._mask_checked = False
        
        train_cfg = config.get('training', {})
        self.gradient_accumulation_steps = train_cfg.get('gradient_accumulation_steps', 1)
        self.use_amp = train_cfg.get('use_amp', False)
        self.max_grad_norm = float(train_cfg.get('max_grad_norm', 1.0))
        self.warmup_epochs = train_cfg.get('warmup_epochs', 0)
        self.min_lr = float(train_cfg.get('min_lr', 1e-7))
        
        print("Trainer initialization completed\n")
    
    def _setup_device(self):
        if torch.cuda.is_available() and self.config.get('cuda', True):
            main_gpu = self.config.get('main_gpu', 0)
            device = torch.device(f'cuda:{main_gpu}')
            torch.cuda.set_device(device)
            print(f"Using single GPU: cuda:{main_gpu}")
            
            windows_opt = self.config.get('windows_optimization', {})
            torch.backends.cudnn.benchmark = windows_opt.get('cudnn_benchmark', True)
            torch.backends.cudnn.deterministic = windows_opt.get('cudnn_deterministic', False)
            torch.backends.cudnn.allow_tf32 = windows_opt.get('allow_tf32', True)
            
            alloc_conf = windows_opt.get('memory_alloc_conf', 'max_split_size_mb:256')
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = alloc_conf
        else:
            device = torch.device('cpu')
            print("Using CPU for training (CUDA unavailable or disabled)")
        
        self.device = device
        return device
    
    def _init_tensorboard(self):
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = os.path.join('runs_multiview', f'run_{timestamp}')
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"TensorBoard log directory: {log_dir}")
    
    def _init_data_loaders(self):
        print("Initializing data loaders...")
        
        self.tokenizer = MOFTokenizer(
            self.config['vocab_path'],
            model_max_length=512,
            padding_side='right'
        )
        
        dataset_config = self.config['graph_dataset']
        print(f"Loading dataset: {dataset_config['root_dir']}")
        self.dataset = CIFData(
            **dataset_config,
            tokenizer=self.tokenizer
        )
        print(f"Dataset size: {len(self.dataset)} samples")
        
        dl_config = self.config.get('dataloader', {})
        val_ratio = float(dl_config.get('val_ratio', 0.05))
        num_workers = dl_config.get('num_workers', 1)
        pin_memory = dl_config.get('pin_memory', True)
        prefetch_factor = dl_config.get('prefetch_factor')
        persistent_workers = dl_config.get('persistent_workers', False)
        batch_size = self.config['batch_size']
        
        loader_kwargs = {
            'num_workers': num_workers,
            'pin_memory': pin_memory,
        }
        if prefetch_factor is not None:
            loader_kwargs['prefetch_factor'] = prefetch_factor
        if persistent_workers:
            loader_kwargs['persistent_workers'] = persistent_workers
        
        self.train_loader, self.valid_loader = get_train_val_test_loader(
            dataset=self.dataset,
            collate_fn=collate_pool,
            batch_size=batch_size,
            train_ratio=1.0 - val_ratio,
            val_ratio=val_ratio,
            test_ratio=0.0,
            return_test=False,
            shuffle=True,
            **loader_kwargs
        )
        print(f"Train set: {len(self.train_loader)} batches, Validation set: {len(self.valid_loader)} batches")
    
    def _init_loss_function(self):
        self.dual_criterion = BarlowTwinsLoss(
            self.device,
            self.config['batch_size'],
            **self.config['barlow_loss']
        )
    
    def _apply_mask(self, input_ids):
        if self.mask_ratio <= 0:
            return input_ids

        mask_token_id = self.tokenizer.mask_token_id
        if mask_token_id is None:
            raise RuntimeError("Tokenizer must have a mask token to use masking.")

        special_ids = set(self.tokenizer.all_special_ids)
        rand = torch.rand(input_ids.shape, device=input_ids.device)
        is_special = torch.zeros_like(input_ids, dtype=torch.bool)
        for sid in special_ids:
            is_special |= (input_ids == sid)
        mask_positions = (rand < self.mask_ratio) & ~is_special

        masked_ids = input_ids.clone()
        masked_ids[mask_positions] = mask_token_id

        if not self._mask_checked:
            self._mask_checked = True
            original = input_ids.cpu().tolist()
            masked = masked_ids.cpu().tolist()
            num_samples = min(2, len(original))
            for i in range(num_samples):
                orig_tokens = self.tokenizer.convert_ids_to_tokens(original[i])
                masked_tokens = self.tokenizer.convert_ids_to_tokens(masked[i])
                print(f"\n[Mask Debug] Original sample {i}: {orig_tokens}")
                print(f"[Mask Debug] Masked sample {i}: {masked_tokens}")
                mask_pos = [j for j, (o, m) in enumerate(zip(original[i], masked[i])) 
                            if m == mask_token_id]
                if mask_pos:
                    print(f"[Mask Debug]   Mask positions: {mask_pos}")
                else:
                    print(f"[Mask Debug]   No mask in this sample")
        return masked_ids
    
    def _step(self, model_t, model_g, data_i, data_j):
        if model_t.training and self.mask_ratio > 0:
            data_i = self._apply_mask(data_i)
        
        zis = model_t(data_i)
        zjs = model_g(*data_j)
        loss = self.dual_criterion(zis, zjs)
        return loss
    
    def train(self):
        print("\n" + "="*80)
        print("Starting training")
        print("="*80 + "\n")
        
        try:
            structures, _, _ = self.dataset[0]
            orig_atom_fea_len = structures[0].shape[-1]
            nbr_fea_len = structures[1].shape[-1]
            print(f"Model input dimensions: atom features={orig_atom_fea_len}, neighbor features={nbr_fea_len}")
        except:
            print("Using default input dimensions")
            orig_atom_fea_len = 64
            nbr_fea_len = 12
        
        print("Initializing models...")
        model_t = TransformerPretrain(**self.config["Transformer"]).to(self.device)
        model_g = CrystalGraphConvNet(
            orig_atom_fea_len,
            nbr_fea_len,
            **self.config['model_cgcnn']
        ).to(self.device)
        
        self._load_pretrained_weights(model_t, model_g)
        self._print_model_info(model_t, model_g)
        
        optimizer = self._setup_optimizer(model_t, model_g)
        scheduler = self._setup_scheduler(optimizer)
        
        checkpoint_dir = self._setup_checkpoint_directory()
        
        global_step = 0
        best_val_loss = float('inf')
        
        scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        
        for epoch in range(self.config['epochs']):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config['epochs']}")
            print(f"{'='*60}")
            
            train_loss = self._train_epoch(
                model_t, model_g, optimizer, scheduler, scaler,
                global_step, epoch
            )
            
            if (epoch + 1) % self.config.get('eval_every_n_epochs', 1) == 0:
                val_loss = self._validate(model_t, model_g)
                print(f"Validation loss: {val_loss:.6f}")
                self.writer.add_scalar('Loss/Validation', val_loss, epoch)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self._save_models(model_t, model_g, checkpoint_dir, 'best')
                    print(f"Best model saved (loss: {val_loss:.6f})")
            
            self._save_checkpoint(model_t, model_g, optimizer, scheduler, 
                                    epoch, train_loss, checkpoint_dir)
            print(f"Checkpoint saved")
            
            if str(self.device).startswith('cuda'):
                torch.cuda.empty_cache()
                if epoch % 5 == 0:
                    self._show_gpu_memory()
        
        self._finish_training(checkpoint_dir, best_val_loss)
    
    def _train_epoch(self, model_t, model_g, optimizer, scheduler, scaler, global_step, epoch):
        model_t.train()
        model_g.train()
        
        epoch_loss = 0.0
        batch_count = 0
        optimizer.zero_grad()
        
        if TQDM_AVAILABLE:
            loader = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        else:
            loader = self.train_loader
            print(f"Training... (total {len(self.train_loader)} batches)")
        
        for batch_idx, (input_1, input_2, batch_cif_ids) in enumerate(loader):
            data_i, data_j = self._prepare_batch_data(input_1, input_2)
            
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                loss = self._step(model_t, model_g, data_i, data_j)
                loss = loss / self.gradient_accumulation_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(model_t.parameters()) + list(model_g.parameters()),
                    max_norm=self.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
            
            epoch_loss += loss.item() * self.gradient_accumulation_steps
            batch_count += 1
            
            current_lr = optimizer.param_groups[0]['lr']
            if TQDM_AVAILABLE:
                loader.set_postfix({
                    'loss': f"{loss.item() * self.gradient_accumulation_steps:.4f}",
                    'lr': f"{current_lr:.2e}"
                })
            elif batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}: loss={loss.item() * self.gradient_accumulation_steps:.4f}, LR={current_lr:.2e}")
            
            if global_step % self.config.get('log_every_n_steps', 10) == 0:
                self.writer.add_scalar('Loss/Train', loss.item() * self.gradient_accumulation_steps, global_step)
                self.writer.add_scalar('Learning_Rate', current_lr, global_step)
                if str(self.device).startswith('cuda'):
                    gpu_memory = torch.cuda.memory_allocated() / (1024**3)
                    self.writer.add_scalar('Memory/GPU_Allocated', gpu_memory, global_step)
            
            global_step += 1
        
        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"Training loss: {avg_loss:.6f}")
        return avg_loss
    
    def _show_gpu_memory(self):
        if torch.cuda.is_available():
            print("GPU memory usage:")
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / (1024**3)
                reserved = torch.cuda.memory_reserved(i) / (1024**3)
                print(f"  GPU {i}: Allocated {allocated:.2f}GB, Reserved {reserved:.2f}GB")
    
    def _prepare_batch_data(self, input_1, input_2):
        if str(self.device).startswith('cuda'):
            input_graph = (
                input_1[0].to(self.device, non_blocking=True),
                input_1[1].to(self.device, non_blocking=True),
                input_1[2].to(self.device, non_blocking=True),
                [crys_idx.to(self.device, non_blocking=True) for crys_idx in input_1[3]]
            )
            input_transformer = input_2.to(self.device, non_blocking=True)
        else:
            input_graph = (input_1[0], input_1[1], input_1[2], input_1[3])
            input_transformer = input_2
        return input_transformer, input_graph
    
    def _validate(self, model_t, model_g):
        model_t.eval()
        model_g.eval()
        
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            loader = tqdm(self.valid_loader, desc="Validation", leave=False) if TQDM_AVAILABLE else self.valid_loader
            for input_1, input_2, batch_cif_ids in loader:
                data_i, data_j = self._prepare_batch_data(input_1, input_2)
                loss = self._step(model_t, model_g, data_i, data_j)
                batch_size = len(batch_cif_ids)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
        
        model_t.train()
        model_g.train()
        return total_loss / total_samples if total_samples > 0 else float('inf')
    
    def _load_pretrained_weights(self, model_t, model_g):
        fine_tune_from = self.config.get('fine_tune_from', 'None')
        if fine_tune_from and fine_tune_from.lower() != 'none':
            try:
                checkpoint_dir = os.path.join('./runs_multiview', fine_tune_from, 'checkpoints')
                import glob
                t_checkpoints = glob.glob(os.path.join(checkpoint_dir, 'model_t_*.pth'))
                g_checkpoints = glob.glob(os.path.join(checkpoint_dir, 'model_g_*.pth'))
                if t_checkpoints and g_checkpoints:
                    t_checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]) 
                                     if x.split('_')[-1].split('.')[0].isdigit() else -1)
                    g_checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]) 
                                     if x.split('_')[-1].split('.')[0].isdigit() else -1)
                    model_t_path = t_checkpoints[-1]
                    model_g_path = g_checkpoints[-1]
                    print("Loading pretrained weights:")
                    print(f"  Transformer: {os.path.basename(model_t_path)}")
                    print(f"  Graph network: {os.path.basename(model_g_path)}")
                    model_t.load_state_dict(torch.load(model_t_path, map_location=self.device))
                    model_g.load_state_dict(torch.load(model_g_path, map_location=self.device))
                    print("Pretrained weights loaded successfully")
                else:
                    print("Pretrained weight file not found")
            except Exception as e:
                print(f"Failed to load pretrained weights: {e}")
        else:
            print("Training from scratch")
    
    def _print_model_info(self, model_t, model_g):
        params_t = sum(p.numel() for p in model_t.parameters())
        params_g = sum(p.numel() for p in model_g.parameters())
        print(f"\nModel parameter statistics:")
        print(f"  Transformer: {params_t:,} parameters")
        print(f"  Graph convolution network: {params_g:,} parameters")
        print(f"  Total: {params_t + params_g:,} parameters")
        print(f"Transformer configuration:")
        print(f"  Hidden dimension: {self.config['Transformer']['d_model']}")
        print(f"  Number of attention heads: {self.config['Transformer']['nhead']}")
        print(f"  Feedforward network dimension: {self.config['Transformer']['d_hid']}")
        print(f"  Number of layers: {self.config['Transformer']['nlayers']}")
        print(f"Graph network configuration:")
        print(f"  Hidden dimension: {self.config['model_cgcnn']['h_fea_len']}")
        print(f"  Number of convolution layers: {self.config['model_cgcnn']['n_conv']}")
        print(f"  Number of hidden layers: {self.config['model_cgcnn']['n_h']}")
    
    def _setup_optimizer(self, model_t, model_g):
        optim_config = self.config.get('optim', {})
        lr = float(optim_config.get('init_lr', 1e-5))
        weight_decay = float(optim_config.get('weight_decay', 1e-7))
        betas = optim_config.get('betas', (0.9, 0.999))
        eps = float(optim_config.get('eps', 1e-8))
        amsgrad = bool(optim_config.get('amsgrad', False))
        
        if isinstance(betas, list):
            betas = tuple(float(b) for b in betas)
        elif isinstance(betas, tuple):
            betas = tuple(float(b) for b in betas)
        else:
            betas = (0.9, 0.999)
        
        optimizer = torch.optim.AdamW(
            list(model_t.parameters()) + list(model_g.parameters()),
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            amsgrad=amsgrad
        )
        print(f"Optimizer: AdamW, LR={lr}, WD={weight_decay}, betas={betas}, eps={eps}, amsgrad={amsgrad}")
        return optimizer
    
    def _setup_scheduler(self, optimizer):
        steps_per_epoch = len(self.train_loader) // self.gradient_accumulation_steps
        total_steps = steps_per_epoch * self.config['epochs']
        
        if self.warmup_epochs > 0:
            warmup_steps = steps_per_epoch * self.warmup_epochs
            warmup_scheduler = LinearLR(
                optimizer,
                start_factor=0.01,
                total_iters=warmup_steps
            )
            cosine_scheduler = CosineAnnealingLR(
                optimizer,
                T_max=total_steps - warmup_steps,
                eta_min=self.min_lr
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_steps]
            )
            print(f"Learning rate scheduler: SequentialLR (warmup {warmup_steps} steps + cosine annealing {total_steps - warmup_steps} steps)")
        else:
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=total_steps,
                eta_min=self.min_lr
            )
            print(f"Learning rate scheduler: CosineAnnealingLR, T_max={total_steps}, eta_min={self.min_lr}")
        
        return scheduler
    
    def _setup_checkpoint_directory(self):
        checkpoint_dir = os.path.join(self.writer.log_dir, 'checkpoints')
        _save_config_file(checkpoint_dir)
        print(f"Checkpoint save directory: {checkpoint_dir}")
        return checkpoint_dir
    
    def _save_models(self, model_t, model_g, checkpoint_dir, suffix):
        torch.save(model_t.state_dict(), 
                  os.path.join(checkpoint_dir, f'model_t_{suffix}.pth'))
        torch.save(model_g.state_dict(), 
                  os.path.join(checkpoint_dir, f'model_g_{suffix}.pth'))
    
    def _save_checkpoint(self, model_t, model_g, optimizer, scheduler, 
                        epoch, loss, checkpoint_dir):
        checkpoint = {
            'epoch': epoch,
            'loss': loss,
            'model_t_state_dict': model_t.state_dict(),
            'model_g_state_dict': model_g.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'config': self.config
        }
        torch.save(checkpoint, 
                  os.path.join(checkpoint_dir, f'checkpoint_epoch{epoch+1}.pth'))
    
    def _finish_training(self, checkpoint_dir, best_val_loss):
        print(f"\n{'='*80}")
        print("Training completed!")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Model save directory: {checkpoint_dir}")
        print(f"{'='*80}\n")
        self.writer.close()

def load_config_safely(config_path):
    if not os.path.exists(config_path):
        print(f"Error: configuration file '{config_path}' does not exist!")
        return None
    
    encodings = ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']
    for encoding in encodings:
        try:
            with open(config_path, 'r', encoding=encoding) as f:
                config = yaml.safe_load(f)
            if config is not None:
                print(f"Successfully loaded config with encoding {encoding}")
                return config
        except:
            continue
    
    try:
        with open(config_path, 'rb') as f:
            content = f.read()
        content_str = content.decode('utf-8-sig', errors='ignore')
        config = yaml.safe_load(content_str)
        if config is not None:
            print("Successfully loaded config with utf-8-sig encoding")
            return config
    except Exception as e:
        print(f"Failed to load config: {e}")
    return None

def main():
    print("="*80)
    print("Windows multi-view self-supervised learning pretraining")
    print("Optimized for RTX 3090 (single GPU mode)")
    print("="*80)
    
    config_path = "config_multiview.yaml"
    config = load_config_safely(config_path)
    if config is None:
        print("Unable to load config, exiting")
        sys.exit(1)
    
    print("\nConfiguration summary:")
    print(f"  Epochs: {config.get('epochs', 'not set')}")
    print(f"  Batch size: {config.get('batch_size', 'not set')}")
    print(f"  Dataset: {config.get('graph_dataset', {}).get('root_dir', 'not set')}")
    print(f"  Learning rate: {config.get('optim', {}).get('init_lr', 'not set')}")
    
    config['use_multi_gpu'] = False
    config['use_data_parallel'] = False
    config['gpu_list'] = [0]
    print(f"  Single GPU mode: GPU 0")
    
    required = ['batch_size', 'epochs', 'graph_dataset', 'vocab_path']
    for key in required:
        if key not in config:
            print(f"Error: missing required configuration item '{key}'")
            sys.exit(1)
    
    try:
        trainer = SingleGPUTrainer(config)
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nTraining error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()