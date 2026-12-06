from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import os

import utils


def extract_counts_topicwise(cnts_dict, kw):
    yrs = np.sort(list(cnts_dict))
    cnts = np.zeros(len(yrs))
    for i,y in enumerate(yrs):
        df = cnts_dict[y][cnts_dict[y].keyword==kw]
        if len(df)>0:
            cnts[i] = df['count']
            
    return cnts


def topicwise_selection(args):
    '''
    `input path` should have the following structure:
    
    input-path
    |
    |- 1993/
         |- topic_cnts_dict.pkl
         |- embeddings.pkl
         |- distances.pkl
    |- 1994/
         |- topic_cnts_dict.pkl
         |- embeddings.pkl
         |- distances.pkl
    |- ...
    |- WOS_Subfields.tsv
    
    
    When running for a year=yr, we need to have all three files for folder `yr`,
    but only embeddings and distances files for the last three years `yr-1`, `yr-2` and `yr-3`.
    '''

    base_path = args.input
    out_path = args.output
    yr = args.year

    print(f'Will work on data for year {yr}..')
    
    # preparing subfield dataframe
    wos_subfields = pd.read_csv(os.path.join(base_path, "WOS_Subfields.tsv"), sep='\t')
    wos_subfields['subfields'] = wos_subfields.subfields.str.lower()
    wos_subfields['fields'] = wos_subfields.fields.str.lower()

    # loading topicwise count dictionary (make sure this is already saved)
    topcnt_path = os.path.join(base_path, f"{yr}/topic_cnts_dict.pkl")
    topic_cnts_dict = pd.read_pickle(topcnt_path)

    # preparing the fields (subjects)
    cand_fields = set(wos_subfields.fields.str.split(', ').explode())
    cand_fields -= {'?'}

    print(f'Will work on the following {len(cand_fields)}:')
    print(cand_fields)

    # prearing the linear regressor
    xrange = -np.flip(np.arange(6))
    regressor = LinearRegression()

    # loading embeddings and distance matrices
    eka = utils.EKA(yr, base_path)
    eka.load_dists_embs()
    
    stats = {}
    for top in cand_fields:
        print(top+'\n'+'='*40)
        top_subfields = wos_subfields[wos_subfields['fields'].str.contains(top)]['subfields'].tolist()
        one_tcd = {}
        for y in range(yr-5, yr+1):
            # restricting to subfields of the current topic indicated by "top"
            df = topic_cnts_dict[y][topic_cnts_dict[y].subject.isin(top_subfields)]
            # for each keyword, consider counts coming from all its subfields
            one_tcd[y] = df.groupby('keyword')['count'].aggregate(sum).reset_index()

        top_stats = {'total': len(one_tcd[yr])}

        # go to next topic if there is no keywords for this year and this topic
        if len(one_tcd[yr])==0:
            stats[top] = top_stats
            with open(os.path.join(out_path, f"stats.json"), "w") as f:
                json.dump(stats, f, indent=4)
            continue
        
        # creating the areas 
        # ------------------
        # seeds are the central keywords in the areas = unique keywords existing for this topic and this year
        #                                                      AND are also assigned an embedding based on the 
        #                                                      deepwalk algorithm
        #
        # but when creating the areas, we consider all keywords visited in that year regardless of their topic
        # (based on the way we implemented `get_areas` method of EKA class
        ukws = one_tcd[yr].keyword.values 
        seeds = eka.key_df[eka.key_df.Keyword.isin(ukws)].Keyword.values 
        eka.get_areas(seeds)

        top_stats['with_embed'] = len(eka.areas)
        print('# areas: ', len(eka.areas))

        av_dist_diffs = utils.get_av_dist_diffs(eka)

        # topicwise convergence analysis
        mean_adds = np.mean(np.stack(av_dist_diffs, axis=0), axis=0)

        failed_fitting = []
        kws_valid = []
        kws_exp_coeffs = []
        kws_r2s = []
        kws_shares = []
        for i,kw in tqdm(enumerate(seeds), leave=True, position=0):
            recent_cnts = extract_counts_topicwise(one_tcd, kw)

            try:
                a,b,c,r2 = utils.fit_exp(recent_cnts, xrange, regressor)

                kws_exp_coeffs += [b]
                kws_r2s += [r2]
                kws_shares += [recent_cnts[-1]]
                kws_valid += [kw]
            except:
                failed_fitting += [kw]

        kws_valid = np.array(kws_valid)
        kws_exp_coeffs = np.array(kws_exp_coeffs)
        kws_r2s = np.array(kws_r2s)
        kws_shares = np.array(kws_shares)
        kws_norm_shares = kws_shares / sum(kws_shares)

        # second-layer: only keep the keywords in seeds for which 
        # an exponential function could be fitted
        bins = pd.DataFrame(seeds)[0].isin(kws_valid)
        kws_adds = mean_adds[bins]

        # printing length of the final arrays
        top_stats['after_expfit'] = len(kws_valid)
        print(kws_valid.shape, kws_exp_coeffs.shape, kws_norm_shares.shape, kws_adds.shape)

        # average ranking
        avranks = utils.average_ranking([-kws_adds, kws_exp_coeffs, kws_norm_shares, kws_r2s])
        sorted_inds = np.argsort(avranks)
        sorted_kws = kws_valid[sorted_inds]
        nsel = int(len(kws_valid)*.01)
        selected_kws = list(kws_valid[sorted_inds[:nsel]])
    
        top_stats['n_selected'] = nsel

        if nsel>0:
            # getting the areas corresponding to the selected keywords
            allkws_df = pd.DataFrame(seeds)
            selkws_df = pd.DataFrame(selected_kws)
            selkws_indx = pd.merge(allkws_df.reset_index(), selkws_df, on=0, how='right')['index'].values
    
            with open(os.path.join(out_path, f"{top.replace(' ','_')}_avranks.json"), "w") as f:
                json.dump([eka.areas[i] for i in selkws_indx], f, indent=4)

                
        stats[top] = top_stats 
        with open(os.path.join(out_path, f"stats.json"), "w") as f:
            json.dump(stats, f, indent=4)


    
def main():

    parser = ArgumentParser("deepwalk",
                            formatter_class=ArgumentDefaultsHelpFormatter,
                            conflict_handler='resolve')

    # input path to the folder with yearwise structure, having one folder per year 
    parser.add_argument('--input', required=True, type=str, help='Path to input data')
    parser.add_argument('--output', required=True, type=str, help='Path to save the results')
    parser.add_argument('--year', required=True, type=int, help='Year of analysis')

    args = parser.parse_args()
    topicwise_selection(args)

if __name__ == '__main__':
    sys.exit(main())


