from tqdm import tqdm
import pandas as pd
import numpy as np
import itertools
import pickle
import json
import os

from scipy.stats import rankdata
from scipy.optimize import curve_fit
from sklearn.preprocessing import normalize
from sklearn.linear_model import LinearRegression


class EKA(object):

    def __init__(self, yr, base_path):

        self.yr = yr
        self.base_path = base_path

        # loading and normalizing keyword embeddings
        embkw_path = os.path.join(self.base_path, f"{yr}/embeddings.pkl")
        self.key_df = pd.read_pickle(embkw_path)
        E = self.key_df.Embedding.to_numpy()
        E = np.stack(E, axis=0)
        self.En = normalize(E, axis=1, norm='l2')


    def get_areas(self, seeds, top_n=25):
        '''Preparing a set of areas--i.e., a set of keywords--based on a set of 
        initial seed keywords'''

        d_emb = self.En.shape[1]

        # extracting embedding for the seeds
        dict_mat = np.zeros((len(seeds), d_emb))
        for i,kw in enumerate(seeds):
            dict_mat[i,:] = self.key_df[self.key_df.Keyword == kw].Embedding.values[0]
        dict_mat = normalize(dict_mat, axis=1, norm='l2')

        # cosine similarity
        sims = dict_mat @ self.En.T
        sorted_inds = np.argsort(sims, axis=1)[:,-top_n:]
        self.areas = [self.key_df.iloc[sorted_inds[i,:],1].tolist()
                      for i in range(sorted_inds.shape[0])]


    def load_dists_embs(self, m=3):
        '''Loading embedding and distances data-frames of the previous years. 
        We have only loaded the embedding of the current year so far.'''

        self.key_dfs = {'t': self.key_df}
        with open(os.path.join(self.base_path, f"{self.yr}/distances.pkl"), 'rb') as f:
            self.dist_dfs = {'t': pickle.load(f)}
            
        for i in range(1,m+1):
            
            embkw_path = os.path.join(self.base_path, f"{self.yr-i}/embeddings.pkl")
            with open(embkw_path, 'rb') as f:
                self.key_dfs[f't-{i}'] = pickle.load(f)
                
            dist_path = os.path.join(self.base_path, f"{self.yr-i}/distances.pkl")
            with open(dist_path, 'rb') as f:
                self.dist_dfs[f't-{i}'] = pickle.load(f)



def get_av_dist_diffs(eka):
    '''For computing the average distance-differences for all the areas, we should
        have run two above methods (get_areas and load_dist_embs).'''

    areas_av_diffs = []
    for i in range(len(eka.key_dfs)-1):

        keys = eka.key_dfs['t' if i==0 else f't-{i}']
        dists = eka.dist_dfs['t' if i==0 else f't-{i}']
        keys_prev = eka.key_dfs[f't-{i+1}']
        dists_prev = eka.dist_dfs[f't-{i+1}']

        # going through all the areas and computing a convergence score for t-i, t-(i+1)
        print(f'Computing convergence score for: ', 't' if i==0 else f't-{i}', f' t-{i+1}')
        av_diffs_i = np.zeros(len(eka.areas))
        for j,area in tqdm(enumerate(eka.areas), leave=True, position=0):
            # take all keywords that exists in the previous year
            overlap = [x for x in area if (x in keys.Keyword.values) and (x in keys_prev.Keyword.values)]

            # if no overlap or just one overlap, ignore
            if len(overlap)<=1:
                av_diffs_i[j] = np.nan
                continue

            # otherwise compute all pairwise distances in both times, t-i and t-(i+1)
            kws_inds      =  np.where(keys.Keyword.isin(overlap))[0]
            kws_inds_prev =  np.where(keys_prev.Keyword.isin(overlap))[0]

            diffs = []
            for pair in itertools.combinations(np.arange(len(overlap)), 2):
                diffs += [dists[kws_inds[pair[0]],
                                kws_inds[pair[1]]] -
                          dists_prev[kws_inds_prev[pair[0]],
                                     kws_inds_prev[pair[1]]]
                          ]
                
            av_diffs_i[j] = np.mean(diffs)

        areas_av_diffs += [av_diffs_i]

    return areas_av_diffs


def exp_func(x, a, b, c):
    return a * np.exp(b * x) + c


def fit_exp(res_cnts, xrange, lin_regressor):
    '''Fitting exponential function to a set of temporal counts

    We first fit a linear regression on log-counts as a means of giving a reasonable 
    initiation of the exponential parameters.

    The function will get a linear regressor as the input so that it does not
    construct a linear regression object each time it is called.'''

    
    # fitting linear regression on log-counts
    res_cnts[res_cnts==0] = 1e-3
    lin_regressor.fit(xrange.reshape(-1,1), np.log(res_cnts))
    b0,m = lin_regressor.intercept_, lin_regressor.coef_[0]
    
    # using lin-reg results as initial point for exponential fitting
    p0 = (np.exp(b0), m, 0)
    a,b,c = curve_fit(exp_func, xrange, res_cnts, p0=p0, maxfev=2000)[0]
    
    # computing RMSE of the fitting function
    centered = res_cnts - np.mean(res_cnts)
    sst = np.sum(centered**2)
    
    preds = exp_func(xrange,a,b,c)
    resids = res_cnts - preds
    sse = np.sum(resids**2)
    
    r2 = 1 - sse/sst
    
    return a,b,c,r2


def average_ranking(scores, weights=None):
    '''Averaging ranking according to a set of scores

    The scores are such that higher ranks will be given to higher scores,
    hence rank 1 will be for the maximum score'''

    n = len(scores)
    if weights is None:
        weights = np.ones(n)/n

    R = np.zeros(len(scores[0]))
    for i in range(n):
        R += weights[i]*rankdata(-scores[i])

    return R
    
    
