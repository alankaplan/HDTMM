#!/usr/bin/env python

import numpy as np
import model
import sys
import pickle

class msel:
    def __init__(self, model_def):
        self.model_def = model_def

    def setM(self, M=range(1, 11)):
        self.M = M
        self.models = [model.hdtmm(self.model_def, i0) for i0 in M]

    def estimate(self, data, verbose=False, th=0.001):
        N = len(data)
        bic = []
        for m0 in self.models:
            if verbose:
                sys.stdout.write('M = %i\n'%m0.M)
                sys.stdout.flush()
            m0.estimate(data, verbose, th, selbest=False)
            ll = m0.LL(data, m0.P)
            b = m0.num_params*np.log(N) - 2*ll
            bic.append(b)
            if verbose:
                sys.stdout.write('  bic = %f\n'%b)
                sys.stdout.flush()
        self.bic = bic

    def save(self, fout):
        with open(fout, 'wb') as fid:
            pickle.dump(self.__dict__, fid)

    def load(self, fin):
        with open(fin, 'rb') as fid:
            self.__dict__ = pickle.load(fid)
