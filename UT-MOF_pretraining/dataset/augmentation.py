from __future__ import print_function, division

import csv
import functools
import json
import os
import random
import ase
from ase.io import read, write
import warnings
import numpy as np
from pymatgen.core.structure import Structure
import glob
from ase.io import  read, write
from ase import Atoms,Atom
from pymatgen.core.operations import SymmOp
from pymatgen.transformations.transformation_abc import AbstractTransformation
import math
from typing import Optional, Union
from pymatgen.core.structure import Molecule, Structure


class AseAtomsAdaptor:

    @staticmethod
    def get_atoms(structure, **kwargs):
        if not structure.is_ordered:
            raise ValueError("ASE Atoms only supports ordered structures")
        if not ase_loaded:
            raise ImportError(
                "AseAtomsAdaptor requires ase package.\n" "Use `pip install ase` or `conda install ase -c conda-forge`"
            )
        symbols = [str(site.specie.symbol) for site in structure]
        positions = [site.coords for site in structure]
        if hasattr(structure, "lattice"):
            cell = structure.lattice.matrix
            pbc = True
        else:
            cell = None
            pbc = None
        return Atoms(symbols=symbols, positions=positions, pbc=pbc, cell=cell, **kwargs)

    @staticmethod
    def get_structure(atoms, cls=None):
        symbols = atoms.get_chemical_symbols()
        positions = atoms.get_positions()
        lattice = atoms.get_cell()

        cls = Structure if cls is None else cls
        return cls(lattice, symbols, positions, coords_are_cartesian=True)


class RotationTransformation(AbstractTransformation):

    def __init__(self):
        self.axis = None
        self.angle = None

    def apply_transformation(self, structure, axis, angle, angle_in_radians=False):
        self.axis = axis
        self.angle = angle
        self.angle_in_radians = angle_in_radians
        self._symmop = SymmOp.from_axis_angle_and_translation(self.axis, self.angle, self.angle_in_radians)

        s = structure.copy()
        s.apply_operation(self._symmop, fractional=True)
        return s

    def __str__(self):
        return "Rotation Transformation about axis " + "{} with angle = {:.4f} {}".format(
            self.axis, self.angle, "radians" if self.angle_in_radians else "degrees"
        )

    def __repr__(self):
        return self.__str__()

    @property
    def inverse(self):
        return RotationTransformation(self.axis, -self.angle, self.angle_in_radians)

    @property
    def is_one_to_many(self):
        return False


class PerturbStructureTransformation(AbstractTransformation):

    def __init__(
        self,
        distance: float = 0.01,
        min_distance: Optional[Union[int, float]] = None,
    ):
        self.distance = distance
        self.min_distance = min_distance

    def apply_transformation(self, structure: Structure) -> Structure:
        s = structure.copy()
        s.perturb(self.distance, min_distance=self.min_distance)
        return s

    def __str__(self):
        return "PerturbStructureTransformation : " + "Min_distance = {}".format(self.min_distance)

    def __repr__(self):
        return self.__str__()

    @property
    def inverse(self):
        return None

    @property
    def is_one_to_many(self):
        return False


class SwapAxesTransformation(object):
    def __init__(self, p=0.5):
        self.p = p

    def apply_transformation(self, crys):
        if random.random() > self.p:
            return AseAtomsAdaptor.get_structure(crys)
        else:
            atoms = crys.copy()
            cell = atoms.cell

            choice = np.random.choice(3, 2, replace=False)
            cell[:,[choice[0], choice[1]]] = cell[:,[choice[1], choice[0]]]
            cell[[choice[0], choice[1]]] = cell[[choice[1], choice[0]]]
            atoms.cell = cell
            angles = (cell.angles())
            angles[[choice[0], choice[1]]] = angles[[choice[1], choice[0]]]
            cell.angles  = angles
            pos = (atoms.positions)
            pos[:,[choice[0], choice[1]]] = pos[:,[choice[1], choice[0]]]
            atoms.arrays["positions"] = pos

            return AseAtomsAdaptor.get_structure(atoms)

    def __str__(self):
        return "SwapAxesTransformation"

    def __repr__(self):
        return self.__str__()

class RemoveSitesTransformation(AbstractTransformation):

    def __init__(self):

        self.indices_to_remove = None

    def apply_transformation(self, structure, indices_to_remove):
        self.indices_to_remove = indices_to_remove
        s = structure.copy()
        s.remove_sites(self.indices_to_remove)
        return s

    def __str__(self):
        return "RemoveSitesTransformation :" + ", ".join(map(str, self.indices_to_remove))

    def __repr__(self):
        return self.__str__()

    @property
    def inverse(self):
        return None

    @property
    def is_one_to_many(self):
        return False

class TranslateSitesTransformation(AbstractTransformation):

    def __init__(self, indices_to_move, translation_vector, vector_in_frac_coords=True):
        self.indices_to_move = indices_to_move
        self.translation_vector = np.array(translation_vector)
        self.vector_in_frac_coords = vector_in_frac_coords

    def apply_transformation(self, structure):
        s = structure.copy()
        if self.translation_vector.shape == (len(self.indices_to_move), 3):
            for i, idx in enumerate(self.indices_to_move):
                s.translate_sites(idx, self.translation_vector[i], self.vector_in_frac_coords)
        else:
            s.translate_sites(
                self.indices_to_move,
                self.translation_vector,
                self.vector_in_frac_coords,
            )
        return s

    def __str__(self):
        return "TranslateSitesTransformation for indices " + "{}, vect {} and vect_in_frac_coords = {}".format(
            self.indices_to_move,
            self.translation_vector,
            self.vector_in_frac_coords,
        )

    def __repr__(self):
        return self.__str__()

    @property
    def inverse(self):
        return TranslateSitesTransformation(self.indices_to_move, -self.translation_vector, self.vector_in_frac_coords)

    @property
    def is_one_to_many(self):
        return False

    def as_dict(self):
        d = MSONable.as_dict(self)
        d["translation_vector"] = self.translation_vector.tolist()
        return d
if __name__ == '__main__':
    cif_file = read("original.cif")

    atoms = cif_file.copy()
    cell = atoms.cell

    choice = np.random.choice(3, 2, replace = False)
    cell[:,[choice[0], choice[1]]] = cell[:,[choice[1], choice[0]]]
    cell[[choice[0], choice[1]]] = cell[[choice[1], choice[0]]]
    atoms.cell = cell
    angles = (cell.angles())
    angles[[choice[0], choice[1]]] = angles[[choice[1], choice[0]]]
    cell.angles  = angles
    pos = (atoms.positions)
    pos[:,[choice[0], choice[1]]] = pos[:,[choice[1], choice[0]]]
    atoms.arrays["positions"] = pos
    rotated_struct = AseAtomsAdaptor.get_structure(atoms)
    print(rotated_struct)

    crystal = Structure.from_file("original.cif")
    angle_to_rotate  = np.random.choice(360, 1, replace = False)
    rotate = RotationTransformation([1,1,1], angle_to_rotate)
    rotated = (rotate.apply_transformation(crystal))

    perturb = PerturbStructureTransformation(distance = 0.05)
    print(perturb.apply_transformation(crystal))
    print(rotate.apply_transformation(perturb.apply_transformation(crystal)))