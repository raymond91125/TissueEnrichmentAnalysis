"""
A script to implement a hypergeometric test procedure.

Author: David Angeles
Date: May 26, 2015
Requires Python > 3.5
Needs:
A tissue dictionary
A control list of gene names
An experimental list of gene names
"""
# -*- coding: utf-8 -*-
import pandas as pd
from scipy import stats
from scipy.special import gammaln
import numpy as np
import os
import sys
from urllib.request import urlopen
import contextlib


def pass_list(user_provided, tissue_dictionary):
    """
    A function to check which genes in provided list are in the dictionary.
    """
    ind = tissue_dictionary.wbid.isin(user_provided)
    present = tissue_dictionary[ind].wbid
    return present


def group_genes(labels_per_gene, max_groups=50, min_size=100):
    """
    Sort genes into groups with similar numbers of labels.

    Groups hold roughly equal numbers of genes. Genes with the same number of
    labels are always in the same group, so there can be fewer groups than
    max_groups. A dictionary with few genes gets fewer groups, so that they
    hold about min_size genes or more.

    Returns an array with the group number of each gene.
    """
    n_groups = max(1, min(max_groups, len(labels_per_gene)//min_size))
    # whole-number positions give the same groups with any version of numpy
    last = len(labels_per_gene) - 1
    edges = np.sort(labels_per_gene)[np.arange(1, n_groups)*last//n_groups]
    groups = np.searchsorted(np.unique(edges), labels_per_gene, side='left')
    return np.unique(groups, return_inverse=True)[1]


def matched_test(gene_list, tissue_df):
    """
    Compare a gene list with random lists of equally well annotated genes.

    Genes are sorted into groups by their number of labels, and the list is
    treated as a random draw from each group. The number of genes with a label
    is then a sum of independent hypergeometric variables, one for each group,
    and its exact distribution gives the p-value.

    gene_list should be a list or list-like
    tissue_df should be a pandas df with the wbid as the index

    Returns two arrays, the p-value and the expected number of genes of each
    tissue.
    """
    labels_per_gene = tissue_df.sum(axis=1)
    tissue_df = tissue_df[labels_per_gene > 0]
    groups = group_genes(labels_per_gene[labels_per_gene > 0].values)
    found = tissue_df.values == 1
    in_list = tissue_df.index.isin(gene_list)

    # only groups with genes from the list matter
    used = np.unique(groups[in_list])
    size = np.array([np.sum(groups == g) for g in used])
    drawn = np.array([np.sum(in_list[groups == g]) for g in used])
    labelled = np.array([found[groups == g].sum(axis=0) for g in used])
    observed = found[in_list].sum(axis=0)

    expected = (labelled*(drawn/size)[:, None]).sum(axis=0)

    # log of the factorials, to calculate the hypergeometric probabilities
    log_fact = gammaln(np.arange(len(tissue_df) + 1) + 1)

    def log_choose(n, k):
        return log_fact[n] - log_fact[k] - log_fact[n - k]

    p_vals = np.ones(len(observed))
    for i in np.where(observed > 0)[0]:
        dist = np.ones(1)  # probability of 0, 1, 2... genes with the label
        for n, m, k in zip(size, drawn, labelled[:, i]):
            if k == 0:
                continue
            x = np.arange(max(0, m + k - n), min(m, k) + 1)
            pmf = np.zeros(min(m, k) + 1)
            pmf[x] = np.exp(log_choose(k, x) + log_choose(n - k, m - x) -
                            log_choose(n, m))
            dist = np.convolve(dist, pmf)
        # add the smallest probabilities first
        p_vals[i] = min(1, np.sum(dist[observed[i]:][::-1]))

    return p_vals, expected


def hgf(gene_list, tissue_df, test='annotations'):
    """
    Given a list, returns the p-value for each tissue tested.

    Given a list of tissues and a gene-tissue dictionary,
    returns a p-dictionary for the enrichment of every tissue
    (a p-dictionary is a vector of length equal to the number
    of tissues in the tissue_dictionary, sorted by value).

    The entries of the p-vector are p-values not corrected
    for multiple hypothesis testing.
    gene_list should be a list or list-like
    tissue_dictionary should be a pandas df
    test is what the hypergeometric test counts:
        `annotations` - every gene-term pair is a ball in the urn, so a gene
                        with many terms counts many times
        `genes` - every gene with at least one term is a ball in the urn
        `matched` - like `genes`, but only genes with similar numbers of terms
                    are compared, see matched_test
    """
    if test not in ['annotations', 'genes', 'matched']:
        raise ValueError('test must be one of `annotations`, `genes` or ' +
                         '`matched`')

    # figure out what genes are in the user provided list
    # wanted = pass_list(gene_list, tissue_df)

    # re-index the dictionary s.t. the wbid is the index
    tissue_df = tissue_df.set_index('wbid')

    # number of balls per tissue in the dictionary
    sums_of_tissues = tissue_df.sum()

    # total labels in the dictionary
    total_balls = tissue_df.sum().sum()

    if test in ['genes', 'matched']:
        # a repeated gene must not be counted twice
        gene_list = list(dict.fromkeys(gene_list))

    # slice out the rows from tissue_dictionary that came from the list
    wanted_dictionary = tissue_df.reindex(gene_list)

    # get the total number of labels from each tissue
    wanted_sum = wanted_dictionary.sum()

    # get the total number of balls provided by the user that are in dictionary
    picked = wanted_sum.sum()

    if test == 'genes':
        # count genes instead of labels, leaving out genes without any label
        total_balls = (tissue_df.sum(axis=1) > 0).sum()
        picked = (wanted_dictionary.sum(axis=1) > 0).sum()

    # make a hash with the p-values for enrichment of each tissue.
    p_hash = {}
    exp_hash = {}

    if test == 'matched' and picked > 0:
        p_vals, expected = matched_test(gene_list, tissue_df)
        for i, name in enumerate(tissue_df.columns.values):
            p_hash[name] = p_vals[i]
            if wanted_sum[name] > 0:
                exp_hash[name] = expected[i]
        return p_hash, exp_hash, wanted_dictionary

    for i, name in enumerate(tissue_df.columns.values):
        # if the total number of genes is zero, return p= 1 for all tissues
        if picked == 0:
            p_hash[name] = 1
            continue
        # if a certain tissue has never been called, don't test it
        if wanted_sum[name] == 0:
            p_hash[name] = 1
            continue
        # no. of balls of color name picked
        # total number of balls in urn
        # total number of balls of color name in urn
        # total number of balls picked out
        n_obs = wanted_sum[name]
        s_tissue = sums_of_tissues[name]
        # P(X >= n_obs): sf(k) is P(X > k), so use k = n_obs - 1
        p_hash[name] = stats.hypergeom.sf(n_obs - 1, total_balls, s_tissue,
                                          picked)
        exp_hash[name] = stats.hypergeom.mean(total_balls, s_tissue,
                                              picked)

    # return the p-values, the genes associated with each tissue and the user
    # provided genes associate with each tissue.
    return p_hash, exp_hash, wanted_dictionary


def benjamini_hochberg_stepup(p_vals):
    """
    Given a list of p-values, apply FDR correction and return the q values.
    """
    # sort the p_values, but keep the index listed
    index = [i[0] for i in sorted(enumerate(p_vals), key=lambda x:x[1])]

    # keep the p_values sorted
    p_vals = sorted(p_vals)
    q_vals = [None]*len(p_vals)  # initialize an empty list
    prev_q = 0

    # BH Step Up begins here.
    for i, p in enumerate(p_vals):
        q = len(p_vals)/(i+1)*p  # calculate the q_value for the current point
        q = min(q, 1)  # if q >1, make it == 1
        q = max(q, prev_q)  # preserve monotonicity
        q_vals[i] = q  # store the q_value
        prev_q = q  # update the previous q_value

    # prevent the lowest q value from going to zero
    q_vals = np.asarray(q_vals, dtype=float)
    if np.any(q_vals == 0) and np.any(q_vals != 0):
        # set the min q-value to 10x less than the smallest non-zero value
        q_vals[q_vals == 0] = np.min(q_vals[q_vals != 0])/10

    # return q_vals and the index so we can match up each q-value to its index
    return q_vals, index


def return_enriched_tissues(p_hash, alpha):
    """A function index p-values and call the FDR function."""
    # initialize a list, a hash and a counter
    p_values = list(p_hash.values())
    keys = list(p_hash.keys())

    # FDR
    q_values, index = benjamini_hochberg_stepup(p_values)
    q_hash = {keys[index[pair[0]]]: pair[1] for pair in enumerate(q_values)}
    return q_hash


def enrichment_analysis(gene_list, tissue_df, alpha=0.05, aname='', save=False,
                        show=False, test='annotations'):
    """
    Execute complete enrichment analysis (hypergeometric test, BH correction).

    ------
    Params:
    gene_list: a list of non-redundant WBIDs
    tissue_df: as provided by WormBase (use fetch_dictionary)
    alpha: significance threshold, defaults to 0.05
    aname= filename to use to save results
    show= Whether to print results or not.
    test= what the hypergeometric test counts, `annotations` (default, as
    described in the TEA paper), `genes`, or `matched` (genes, compared with
    genes that have similar numbers of terms)

    -------
    output:
    df_final - the final dataframe containing enriched tissues
    """
    if show:
        print('Executing script\n')

    # always make iterable
    if type(gene_list) in [str]:
        gene_list = [gene_list]

    if len(gene_list) == 0:
        raise ValueError('gene_list is empty!')

    # calculate the enrichment
    p_hash, exp_hash, wanted_dic = hgf(gene_list, tissue_df, test=test)

    # FDR correct
    q_hash = return_enriched_tissues(p_hash, alpha)

    # TODO: is there a better way to do this?
    def get_observed(x):
        """A function to find the number of observations of a tissue x."""
        return wanted_dic[x].sum()

    # slight modification
    # make a dataframe, index will be tissues column
    df_final = pd.DataFrame.from_dict(exp_hash, orient='index')
    # make the tissues their own column:
    df_final.reset_index(level=0, inplace=True)
    df_final.columns = ['Term', 'Expected']
    df_final['Observed'] = df_final.Term.apply(get_observed)  # v. slow
    df_final['Enrichment Fold Change'] = df_final.Observed/df_final.Expected
    df_final['P value'] = df_final.Term.map(p_hash)
    df_final['Q value'] = df_final.Term.map(q_hash)

    df_final.dropna(inplace=True)
    df_final.Observed = df_final.Observed.astype(int)

    df_final.sort_values('P value', inplace=True)

    df_final = df_final[df_final['Q value'] < alpha]

    if show:
        if len(df_final) == 0:
            print('Analysis returned no enriched tissues.')
        else:
            print(df_final)  # print statement for raymond

    if save:
        df_final.to_csv(aname)

    return df_final


def plot_enrichment_results(df, y='logq', title='', analysis='tissue',
                            n_bars=15, save=False, **kwargs):
    """
    A plot function for TEA.

    df: dataframe as output by implement_hypergmt_enrichment_tool
    y: One of 'Fold Change', 'Q value' or a user generated column
    title - Title for the graph, also file name
    analysis - one of `tissue`, `phenotype` or `go`
    n_bars: number of bars to be shown, defaults to 15
    dirGraps: directory to save figures to. if not existent,
    generates a new folder

    ------
    output:
    ax - an axis object holding the graph that was generated
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    # sns.choose_colorbrewer_palette('sequential', as_cmap=False)
    if df.empty:
        print('dataframe is empty!')
        return

    if analysis.lower() not in ['tissue', 'phenotype', 'go']:
        raise ValueError('analysis variable must be one of' +
                         '`tissue`, `phenotype` or `go`')

    analysis = analysis.lower()

    ax = kwargs.pop('ax', None)
    ftype = kwargs.pop('ftype', 'svg')
#
    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 8))

    # sort by q value change
    df.sort_values(['Q value', 'Enrichment Fold Change'],
                   ascending=[True, False], inplace=True)

    # make a logq bar:
    logq = -df['Q value'].apply(np.log10)

    # added August 26 2016:  # added Oct 17, 2024 to limit GO label length
    tissue_ID = 11
    pheno_ID = 19
    go_ID = 10

    if analysis == 'phenotype':
        yvals = df.Term.str[:-pheno_ID-1]
    elif analysis == 'tissue':
        yvals = df.Term.str[:-tissue_ID-1]
    elif analysis == 'go':
        yvals = df.Term.str[:-go_ID-1].str[:73]

    # plot first n_bars
    with sns.axes_style('whitegrid'):
        ax = sns.barplot(x=logq[:n_bars], y=yvals[:n_bars], ax=ax)

    # fix the plot to prettify it
    ax.set_ylabel('Terms', fontsize=15)
    if y.lower() != 'logq':
        ax.set_xlabel(y, fontsize=15)
    else:
        ax.set_xlabel('$-\log_{10}{q}$', fontsize=15)
    ax.tick_params(axis='x', labelsize=13)
    ax.tick_params(axis='y', labelsize=13)
    plt.tight_layout()

    # save
    if save:
        plt.savefig('{0}.{1}'.format(title, ftype), dpi=1200)

    return ax


def fetch_dictionary(analysis='tissue'):
    """
    Fetch the dictionary we want.

    If analysis isn't specified, fetches the tissue dictionary.

    Params:
    ------
    analysis - one of `tissue`, `phenotype` or `go`

    Output:
    data - a dataframe containing the dictionary of interest
    """
    analysis = analysis.lower()
    if analysis not in ['tissue', 'phenotype', 'go']:
        raise ValueError('analysis must be one of `tissue`, `phenotype`' +
                         ' or `go`')

    url_tissue = 'http://caltech.wormbase.org/TissueEnrichmentAnalysis/'

    if analysis == 'tissue':
        url_tissue += 'anatomy_dict.csv'
    elif analysis == 'phenotype':
        url_tissue += 'phenotype_dict.csv'
    elif analysis == 'go':
        url_tissue += 'go_dict.csv'

    try:
        with contextlib.closing(urlopen(url_tissue)) as conn:
            data = pd.read_csv(conn)
            return data
    except:
        print('Cannot fetch dictionary. Please check internet connection.')


# ==============================================================================
# ==============================================================================
# ==============================================================================
# ==============================================================================

if __name__ == '__main__':

    import re
    import argparse
    import matplotlib
    matplotlib.use('Agg')
    import seaborn as sns

    sns.set_context('paper')
    sns.set_style('whitegrid')

    path = './'
    os.chdir(path)

    defQ = 0.1

    parser = argparse.ArgumentParser(description='Run EA.')
    parser = argparse.ArgumentParser()
    parser.add_argument("gene_list",
                        help='The full path to the gene list (WBIDs) you would\
                         like to analyse in .csv format')
    parser.add_argument('title', help='Title for your analysis (shouldn\'t\
                        include file extension)',
                        type=str)
    parser.add_argument('kind', help='What kind of analysis will be ' +
                        'performed. One of `tissue`, `phenotype` or `go`',
                        type=str)
    parser.add_argument("-d", '--dictionary', nargs='?', help='Provide a\
                        dictionary to test. If none given, WormBase URL \
                        will be used to download the corresponding file')
    parser.add_argument("-q", help='Qvalue threshold for significance. \
                        Default is {0} if not provided'.format(defQ),
                        type=float)
    parser.add_argument('-p', '--print', help='Indicate whether you would like \
                        to print results', action='store_true')
    parser.add_argument('-s', "--save", help='Indicate whether to save your \
                        plot.', action='store_true')
    parser.add_argument('-b', "--background", help='Provide a background gene \
                        set as a csv file with a single column without a \
                        column name. Gene names must be in wbid format.',
                        type=str)
    parser.add_argument('-m', "--melted_name", help='Name for gene_to_terms \
                        file. If none provided, defaults to gene_to_terms.csv',
                        type=str)
    args = parser.parse_args()

    gl_name = args.gene_list
    title = args.title
    kind = args.kind

    # optional args
    # load dictionary:
    if args.dictionary:
        dict_name = args.tissue_dictionary
        dictionary = pd.read_csv(dict_name)
    else:
        dictionary = fetch_dictionary(analysis=args.kind)

    # reduce wbids to background set:
    if args.background:
        bg = pd.read_csv(args.background, header=None, names=['wbid'])
        dictionary = dictionary[dictionary.wbid.isin(bg.wbid.values)]

    # warn user if the dictionary is empty after subsetting:
    if len(dictionary) == 0:
        raise ValueError('Dictionary is empty after subsetting')

    # set threshold
    if args.q:
        q = args.q
    else:
        q = defQ

    # print results
    if args.print:
        prnt = True
    else:
        prnt = False

    # save results
    if args.save:
        save = True

    else:
        save = False

    # open gene list:
    gene_list = pd.read_csv(gl_name, header=None, names=['wbid'])

    # perform enrichment analysis:
    df_results = enrichment_analysis(gene_list.wbid.unique(), dictionary,
                                     alpha=q, show=False)

    dfname = title + '.tsv'
    df_results.to_csv(dfname, index=False, sep='\t')

    # melt dictionary:
    melted_dict = pd.melt(dictionary, id_vars='wbid', var_name='term',
                          value_name='found')
    melted_dict = melted_dict[melted_dict.found == 1]

    # keep only terms that were significant:
    melted_dict = melted_dict[melted_dict.term.isin(df_results.Term.values)]

    # keep only relevant genes:
    melted_dict = melted_dict[melted_dict.wbid.isin(gene_list.wbid)]

    # save to file:
    if args.melted_name:
        melted_dict.to_csv(args.melted_name, index=False)
    else:
        melted_dict.to_csv('gene_to_terms.csv', index=False)

    if prnt:
        with open(dfname, 'r') as f:
            printer = f.readlines()

        for value in printer:
            value = value.split('\t')
            for val in value:
                if re.findall("\d+\.\d+", val):
                    ind = value.index(val)
                    x = float(val)
                    value[ind] = '{0:.2g}'.format(x)

            value = '\t'.join(value)
            print(value)

    if save:
        plot_enrichment_results(df_results, title=title, save=save,
                                analysis=args.kind)

    sys.exit()
