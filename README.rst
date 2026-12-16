Tissue Enrichment Analysis (TEA)
================================

This repository holds the scripts to calculate enrichment of a set of
labels using hypergeometric statistics. Results are output to a
dataframe. A standard plotting function is provided, but it is really
just a thin wrapper around a seaborn plot.

Requirements
================================

This library has been developed in Python >= 3.5, using the Anaconda
distribution. Requirements include ``pandas``, ``matplotlib``, ``numpy``,
``scipy`` and ``seaborn``.

Installation
================================
Use ``pip install tissue_enrichment_analysis``

Basic Usage
================================

Web usage
----------------------

Go to `www.wormbase.org/tea <http://www.wormbase.org/tea>`_, input your gene list
and enjoy the results!


Within a Python Script
----------------------

There are really just two main functions that are provided in TEA:
``enrichment_analysis`` and ``plot_enrichment_results``.

A standard call to this library would be as follows:

``import tissue_enrichment_analysis as tea``

``gene_list= some_gene_list``

``tissue_df= tea.fetch_dictionary()``

``df_results= tea.enrichment_analysis(gene_list, tissue_df, aname= 'FileName')``

``tea.plot_enrichment_results(df_results, title= 'FileName')``



Calling from Terminal
---------------------

Gene enrichment analysis can be generated easily by calling the program via terminal using:
``tea tissue_dictionary your_gene_list -[OPTIONS]``

Type
``tea -h`` for help and full documentation.

Counting annotations or genes
-----------------------------

By default, the hypergeometric test counts annotations (gene-term pairs), as
described in the TEA paper, so a gene with many terms counts many times. To
count each gene once instead, use ``test='genes'`` in Python or ``-t genes`` in
the terminal:

``df_results= tea.enrichment_analysis(gene_list, tissue_df, test='genes')``

The two tests give different p-values, and the gene-based test usually reports
more terms. It is sensitive to how well studied the genes are: a list of
well-studied genes can look enriched for many terms. Use a background of the
genes that your experiment could have detected (``-b`` in the terminal).

To correct for how well studied the genes are, use ``test='matched'`` or
``-t matched``. It also counts each gene once, but compares your genes only with
genes that have similar numbers of terms. With a background of fewer than about
200 genes, it is the same as the gene-based test. This option is experimental.



Future Work
================================
We may try to add support for other model organisms!



Contact
================================

If you find any bugs, have suggestions or just want to say hi, feel free
to contact me at dangeles@caltech.edu

Good luck!

David Angeles-Albores

Author:
=======
David Angeles-Albores

Contributors:
================================

Raymond Y. Lee, Juancarlos Chan, Paul W. Sternberg

Acknowledgements
================

With special thanks to the entire worm community!
