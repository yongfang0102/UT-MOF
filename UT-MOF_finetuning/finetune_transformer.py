from tokenizer.mof_tokenizer import MOFTokenizer
from model.transformer import TransformerRegressor, Transformer, regressoionHead
from model.utils import *
from datetime import datetime, timedelta
from time import time
from torch.utils.data import dataset, DataLoader

import os
import csv
import yaml
import shutil
import argparse
import sys
import time
import warnings
import numpy as np
import pandas as pd
from random import sample
from sklearn import metrics
from datetime import datetime
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.optim.lr_scheduler import CosineAnnealingLR
from tensorboardX import SummaryWriter
from dataset.dataset_finetune_transformer import MOF_ID_Dataset

import warnings
warnings.simplefilter("ignore")
warnings.warn("deprecated", UserWarning)
warnings.warn("deprecated", FutureWarning)


def _save_config_file(model_checkpoints_folder):
    if not os.path.exists(model_checkpoints_folder):
        os.makedirs(model_checkpoints_folder)
        shutil.copyfile('./config_ft_transformer.yaml', os.path.join(model_checkpoints_folder, 'config_ft_transformer.yaml'))


class FineTune(object):
    def __init__(self, config, log_dir):
        self.config = config
        self.device = self._get_device()
        self.writer = SummaryWriter(log_dir=log_dir)

        self.random_seed = self.config['dataloader']['randomSeed']
        self.warmup_epochs = self.config.get('warmup_epochs', 0)

        with open(self.config['dataset']['dataPath']) as f:
            reader = csv.reader(f)
            self.mofdata = [row for row in reader]
        self.mofdata = np.array(self.mofdata)
        self.vocab_path = self.config['vocab_path']
        self.tokenizer = MOFTokenizer(self.vocab_path, model_max_length=512, padding_side='right')

        self.train_data, self.valid_data, self.test_data = split_data(
            self.mofdata, 
            valid_ratio=self.config['dataloader']['valid_ratio'], 
            test_ratio=self.config['dataloader']['test_ratio'], 
            randomSeed=self.config['dataloader']['randomSeed']
        )
        
        self.train_dataset = MOF_ID_Dataset(data=self.train_data, tokenizer=self.tokenizer)
        self.valid_dataset = MOF_ID_Dataset(data=self.valid_data, tokenizer=self.tokenizer)
        self.test_dataset = MOF_ID_Dataset(data=self.test_data, tokenizer=self.tokenizer)
        
        loader_kwargs = {
            'batch_size': self.config['batch_size'],
            'num_workers': self.config['num_workers'],
            'drop_last': False,
            'pin_memory': self.config.get('pin_memory', False),
        }
        if self.config['num_workers'] > 0:
            if 'prefetch_factor' in self.config:
                loader_kwargs['prefetch_factor'] = self.config['prefetch_factor']
            if 'persistent_workers' in self.config:
                loader_kwargs['persistent_workers'] = self.config['persistent_workers']
        
        self.train_loader = DataLoader(self.train_dataset, shuffle=True, **loader_kwargs)
        self.valid_loader = DataLoader(self.valid_dataset, shuffle=False, **loader_kwargs)
        self.test_loader = DataLoader(self.test_dataset, shuffle=False, **loader_kwargs)

        self.criterion = nn.MSELoss()
        self.normalizer = Normalizer(torch.from_numpy(self.train_dataset.label))

    def _get_device(self):
        if torch.cuda.is_available() and self.config['gpu'] != 'cpu':
            device = self.config['gpu']
            torch.cuda.set_device(device)
            self.config['cuda'] = True
        else:
            device = 'cpu'
            self.config['cuda'] = False
        print("Running on:", device)
        return device

    def train(self):
        self.transformer = Transformer(**self.config['Transformer'])
        if self.config['cuda']:
            self.transformer = self.transformer.to(self.device)

        model_transformer = self._load_pre_trained_weights(self.transformer)

        model = TransformerRegressor(transformer=model_transformer, d_model=512).to(self.device)
        if self.config['cuda']:
            model = model.to(self.device)

        layer_list = []
        for name, param in model.named_parameters():
            if 'regressionHead' in name:
                print(name, 'new layer')
                layer_list.append(name)
        params = list(map(lambda x: x[1], list(filter(lambda kv: kv[0] in layer_list, model.named_parameters()))))
        base_params = list(map(lambda x: x[1], list(filter(lambda kv: kv[0] not in layer_list, model.named_parameters()))))

        optim_name = self.config['optim']['optimizer']
        weight_decay = float(self.config['optim']['weight_decay'])

        if optim_name == 'SGD':
            optimizer = optim.SGD(
                [{'params': base_params, 'lr': self.config['optim']['lr']*0.2}, {'params': params}],
                self.config['optim']['init_lr'], 
                momentum=self.config['optim']['momentum'], 
                weight_decay=weight_decay
            )
        elif optim_name == 'Adam':
            optimizer = optim.Adam(
                [{'params': base_params, 'lr': self.config['optim']['init_lr']}, 
                 {'params': params, 'lr': self.config['optim']['init_lr'] * 100}],
                weight_decay=weight_decay
            )
        elif optim_name == 'AdamW':
            optimizer = optim.AdamW(
                [{'params': base_params, 'lr': self.config['optim']['init_lr']}, 
                 {'params': params, 'lr': self.config['optim']['init_lr'] * 50}],
                weight_decay=weight_decay
            )
        else:
            raise NameError(f'Optimizer {optim_name} not supported. Allowed: SGD, Adam, AdamW')

        model_checkpoints_folder = os.path.join(self.writer.file_writer.get_logdir(), 'checkpoints')
        _save_config_file(model_checkpoints_folder)

        n_iter = 0
        valid_n_iter = 0
        best_valid_loss = np.inf
        best_valid_mae = np.inf

        total_batches = len(self.train_loader)
        warmup_steps = self.warmup_epochs * total_batches
        init_lr = self.config['optim']['init_lr']

        model.train()

        for epoch_counter in range(self.config['epochs']):
            for bn, (inputs, target) in enumerate(self.train_loader):
                current_step = epoch_counter * total_batches + bn

                if current_step < warmup_steps:
                    warmup_factor = current_step / warmup_steps
                    for param_group in optimizer.param_groups:
                        if 'orig_lr' not in param_group:
                            param_group['orig_lr'] = param_group['lr']
                        param_group['lr'] = param_group['orig_lr'] * warmup_factor
                else:
                    for param_group in optimizer.param_groups:
                        if 'orig_lr' in param_group:
                            param_group['lr'] = param_group['orig_lr']

                input_var = inputs.to(self.device)
                target_normed = self.normalizer.norm(target)
                target_var = Variable(target_normed.to(self.device, non_blocking=True)) if self.config['cuda'] else Variable(target_normed)

                output = model(input_var)
                loss = self.criterion(output, target_var)

                if bn % self.config['log_every_n_steps'] == 0:
                    self.writer.add_scalar('train_loss', loss.item(), global_step=n_iter)
                    current_lr = optimizer.param_groups[0]['lr']
                    print('Epoch: %d, Batch: %d, Loss: %.4f, LR: %.2e' % (epoch_counter+1, bn, loss.item(), current_lr))
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                n_iter += 1

            if epoch_counter % self.config['eval_every_n_epochs'] == 0:
                valid_loss, valid_mae = self._validate(model, self.valid_loader, epoch_counter)
                if valid_mae < best_valid_mae:
                    best_valid_mae = valid_mae
                    torch.save(model.state_dict(), os.path.join(model_checkpoints_folder, 'model.pth'))

                self.writer.add_scalar('valid_loss', valid_loss, global_step=valid_n_iter)
                valid_n_iter += 1
            
        self.model = model

        best_model_path = os.path.join(model_checkpoints_folder, 'model.pth')
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            print("Loaded best model for final evaluation.")
            self.evaluate(self.train_loader, 'train')
            self.evaluate(self.valid_loader, 'valid')
        else:
            print("Best model not found, skipping final evaluation.")

    def _load_pre_trained_weights(self, model):
        try:
            checkpoints_folder = self.config['fine_tune_from']
            load_state = torch.load(os.path.join(checkpoints_folder, 'transformer.pth'), map_location=self.config['gpu'])
            model_state = model.state_dict()

            for name, param in load_state.items():
                if name not in model_state:
                    print('NOT loaded (missing in model):', name)
                    continue
                if model_state[name].shape != param.shape:
                    print(f'Shape mismatch for {name}, skip loading. Expected {model_state[name].shape}, got {param.shape}')
                    continue
                if isinstance(param, nn.parameter.Parameter):
                    param = param.data
                model_state[name].copy_(param)
                print('loaded:', name)
            print("Loaded pre-trained model with success (skipped mismatched layers).")
        except FileNotFoundError:
            print("Pre-trained weights not found. Training from scratch.")
        return model

    def _validate(self, model, valid_loader, n_epoch):
        losses = AverageMeter()
        mae_errors = AverageMeter()

        with torch.no_grad():
            model.eval()
            for bn, (inputs, target) in enumerate(valid_loader):
                input_var = inputs.to(self.device)
                target_normed = self.normalizer.norm(target)
                target_var = Variable(target_normed.to(self.device, non_blocking=True)) if self.config['cuda'] else Variable(target_normed)

                output = model(input_var)
                loss = self.criterion(output, target_var)

                mae_error = mae(self.normalizer.denorm(output.data.cpu()), target)
                losses.update(loss.data.cpu().item(), target.size(0))
                mae_errors.update(mae_error, target.size(0))

            print('Epoch [%d] Validate: [{1}/{2}], '
                  'Loss {loss.val:.4f} ({loss.avg:.4f}), '
                  'MAE {mae_errors.val:.3f} ({mae_errors.avg:.3f})'.format(
                      n_epoch+1, bn+1, len(valid_loader), loss=losses,
                      mae_errors=mae_errors))
        
        model.train()
        print('MAE {mae_errors.avg:.3f}'.format(mae_errors=mae_errors))
        return losses.avg, mae_errors.avg

    def _compute_metrics(self, y_true, y_pred, normalized_loss):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        mask = y_true != 0
        if np.any(mask):
            mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            mape = np.nan
        return {
            'normalized_loss': normalized_loss,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'mape': mape
        }

    def evaluate(self, loader, name):
        self.model.eval()
        targets = []
        preds = []
        total_loss = 0.0
        with torch.no_grad():
            for inputs, target in loader:
                input_var = inputs.to(self.device)
                target_normed = self.normalizer.norm(target)
                target_var = target_normed.to(self.device)
                output = self.model(input_var)
                loss = self.criterion(output, target_var)
                total_loss += loss.item() * target.size(0)
                pred = self.normalizer.denorm(output.data.cpu())
                targets.extend(target.cpu().numpy().flatten())
                preds.extend(pred.numpy().flatten())
        avg_loss = total_loss / len(loader.dataset)
        metrics = self._compute_metrics(targets, preds, avg_loss)
        csv_path = os.path.join(self.writer.file_writer.get_logdir(), f'{name}_metrics.csv')
        pd.DataFrame([metrics]).to_csv(csv_path, index=False)
        print(f"{name} metrics saved to {csv_path}")
        return metrics, targets, preds

    def test(self):
        print('Test on test set')
        model_path = os.path.join(self.writer.file_writer.get_logdir(), 'checkpoints', 'model.pth')
        print("Loading model from:", model_path)
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("Loaded trained model with success.")
        else:
            print("Model file not found, using current model from training.")

        test_metrics, test_targets, test_preds = self.evaluate(self.test_loader, 'test')

        csv_path = os.path.join(self.writer.file_writer.get_logdir(), 'test_results.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['target', 'prediction'])
            for target, pred in zip(test_targets, test_preds):
                writer.writerow((target, pred))
        print(f"Test predictions saved to {csv_path}")

        return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Transformer finetuning')
    parser.add_argument('--seed', default=1, type=int,
                        metavar='Seed', help='random seed for splitting data (default: 1)')
    args = parser.parse_args(sys.argv[1:])

    config = yaml.load(open("config_ft_transformer.yaml", "r"), Loader=yaml.FullLoader)
    print(config)

    if 'mol kg-1_N2_298_0.09' in config['dataset']['data_name']:
        task_name = 'mol kg-1_N2_298_0.09'

    if 'methane-storage-psa_mmol g-1_working_capacity' in config['dataset']['data_name']:
        task_name = 'methane-storage-psa_mmol g-1_working_capacity'
        
    if 'mult_gas_properties_POAVA' in config['dataset']['data_name']:
        task_name = 'mult_gas_properties_POAVA'
                
    if config['fine_tune_from'] == 'scratch':
        ftf = 'scratch'
        ptw = 'scratch'
    else:
        ftf = config['fine_tune_from'].split('/')[-1]
        ptw = config['trained_with']

    seed = config['dataloader']['randomSeed']

    log_dir = os.path.join(
        'training_results/finetuning/Transformer',
        'Trans_{}_{}_{}'.format(ptw, task_name, seed)
    )

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    fine_tune = FineTune(config, log_dir)
    fine_tune.train()
    test_metrics = fine_tune.test()

    fn = 'Trans_{}_{}_{}.csv'.format(ptw, task_name, seed)
    print(fn)
    df = pd.DataFrame([test_metrics])
    csv_path = os.path.join(log_dir, fn)
    if not os.path.isfile(csv_path):
        df.to_csv(csv_path, mode='w', header=True, index=False)
    else:
        df.to_csv(csv_path, mode='a', header=False, index=False)
    print(f"Metrics appended to {csv_path}")