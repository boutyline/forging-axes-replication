"""
    Classes to represent analogies and solutions to analogies. See __main__ at bottom for usage example.
    Created by AGB on 12/29/22.
"""
from gen2_embedding import Gen2Embedding, cossim
import pandas as pd
import numpy as np
import fnmatch
import warnings
from scipy.stats.mstats import zscore as z

from hdw_utils.logger import make_module_logger
logger = make_module_logger("gen2_analogies")

# dictionary mapping from target term to analogy format (we always solve analogies for second term)
TARGET_ANALOGY = {'a' : 'badc', 'b' : 'abcd', 'c' : 'dcba', 'd' : 'cdab'}
# Which analogy term contains the other word in a termPair, e.g., "masculine:feminine::..."
TARGET_PAIRING = {'a' : 'b',    'b' : 'a',    'c':'d',       'd':'c'}


class Analogies:
    def __init__(self, abcd : "pd.DataFrame", em : Gen2Embedding, drop_invalid : bool = True):
        """
        Args:
            abcd: A dataframe containing the word analogies to be evaluated, with columns 'a', 'b', 'c', 'd' and 'section'.
            em: Gen2Embedding for solving analogies
        """
        if all([key in abcd.columns for key in list('abcd')]):
            self._abcd = abcd.copy()
        else:
            raise ValueError(f"Source dataframe missing one of a,b,c,d. Its columns: {abcd.columns}")
        self.em = em

        if drop_invalid:
            self.drop_invalid()

    @property
    def abcd(self):
        return self._abcd

    def _verify_abcd(self):
        """For each analogy (row) in self.abcd, determine if all words in it are valid.
        Returns (list[bool]):
            List of False iff one or more terms in analogy is out of vocab, True otherwise"""
        is_row_valid = lambda row : np.all([el in self.em.vocab for el in row])
        return self.abcd[['a','b','c','d']].apply(is_row_valid, raw=True, axis=1)
    
    def drop_invalid(self):
        """
        Drops all the invalid analogies from self.abcd (see `self._verify_abcd()`)
        """
        valid = self._verify_abcd()
        #logger.info(f"OOV: dropping {np.sum(valid == False)} out of {len(valid)} analogies.")
        if (np.sum(valid == False) > 0):
            logger.warning(f"OOV: dropping {np.sum(valid == False)} out of {len(valid)} analogies.")
        else:
            logger.success(f"All terms in all {len(valid)} analogies are valid.")
        self._abcd = self._abcd.loc[valid]

    # @classmethod
    # def from_file_pd(MyClass, path, em, tolower = True):
    #     srcabcd = pd.read_csv(path, header=0, names=list(
    #         'abcd'), sep=' ', comment=':')
    #     if tolower:
    #         for col in srcabcd.columns:
    #             srcabcd[col] = srcabcd[col].str.lower()
    #     return MyClass(srcabcd, em = em)

    @classmethod
    def from_file(MyClass, path : str, em : Gen2Embedding, tolower = True):
        """Create an Analogies instance from file. Implementation complements of ChatGPT.
        Args:
            path (str): path to analogies file
            em (Gen2Embedding): embedding to evaluate analogies.
            tolower (bool): should all words be lowercased?
        Input file format:
            The input file is a plain text file containing word analogies in the format "a:b::c:d", 
            with one analogy per line. The file is divided into sections by headers that start with a colon (:). 
            Blank lines are skipped. Comments (anything after a #) are ignored.
            Each line of the file should contain four words a b c d separated by spaces, 
            and the section header should be on a separate line. If there are no section headers,
            the section name defaults to "".
            An example file might look like this:
                
                # file with some analogies

                :family                         # we should do well on these
                mother father sister brother
                mother father grandmother grandfather 

                :age 
                boy young man old               # should this be x child y adult instead?
                girl young woman old
        """
        # Open the text file for reading
        with open(path, 'r') as f:
            # Initialize the list of rows for the dataframe
            rows = []
            # Initialize the current header
            header = ""

            # Iterate over the lines in the file
            for line in f:
                # Strip leading and trailing whitespace from the line, and strip away comments
                line = line.strip().split('#')[0].strip()
                if line == '':
                    continue

                if tolower:
                    line = line.lower()

                # If the line is a header, store it as the current header
                if line.startswith(':'):
                    header = line[1:].strip()
                # Otherwise, split the line on whitespace and add a new row to the list of rows, with the header as the fifth column
                else:
                    values = line.split()
                    rows.append(values + [header])

        # Create the dataframe from the list of rows
        df = pd.DataFrame(rows, columns=['a', 'b', 'c', 'd', 'section'])
        return MyClass(df, em = em)


    def evaluate_analogy(self, abcd1 : "dict[str]|pd.Series[str]|list[str]", fmt = 'abcd', algorithm = "angle"):
        """Evaluate a single analogy given in abcd1, solving for second term in `fmt` (default: b).
           Args:
                abcd1 (dict[str] or Series[str] or list[str]): 
                    dict-like containing keywords with keys 'a','b','c','d', 
                    or a list of 4 elements [(]a,b,c,d]
                fmt (str): string specifying the format of this analogy, in terms of a,b,c,d.
                    The string should just contain a permuation of the letters 'abcd', which is then
                        interpreted as a:b::c:d.
                    The analogy is always solved for the second term in the format string,
                        so that, e.g., "abcd" (default format) means "solve a:b::c:d for b".
                algorithm (str):
                    If "angle" (default), we are solving for the similarity in the angle between
                        the two offsets needed to solve the analogy a:b::c:d, e.g., (b-a) and (d-c). 
                        This is the same as PairDirection in Levy and Goldberg (2014).
                    If "allstats", return all stats calculated by Levy and Goldberg (2014)--3CosAdd, 3CosMul, and PairDirection.

        """ 
        if type(abcd1) == list:
            if len(abcd1) == 4:
                abcd1 = dict(zip(list("abcd"), abcd1))
            else:
                raise ValueError("If abcd1 is a list, it must have len == 4")

        trivial_col, target_col, sem_neg_col, sem_pos_col = tuple(list(fmt))
        
        # target_col = trivial_col + sem_pos_col - sem_neg_col
        s_target = abcd1[target_col]
        s_trivial = abcd1[trivial_col]
        s_sem_pos = abcd1[sem_pos_col]
        s_sem_neg = abcd1[sem_neg_col]

        x_target = self.em[s_target]
        x_trivial = self.em[s_trivial]
        x_sem_pos = self.em[s_sem_pos]
        x_sem_neg = self.em[s_sem_neg]
        
        if algorithm == "angle":
            rv = self.calc_analogy_angle(x_trivial = x_trivial, x_sem_pos = x_sem_pos,
                x_sem_neg = x_sem_neg, x_target = x_target)
        elif algorithm == "allstats":
            rv = self.calc_analogy_allstats(x_trivial = x_trivial, x_sem_pos = x_sem_pos,
             x_sem_neg = x_sem_neg, x_target = x_target)
        else:
            raise ValueError(f"Don't know how to use algorithm: {algorithm}")

        rvs = dict(s_target = s_target, s_trivial = s_trivial, s_sem_pos = s_sem_pos, s_sem_neg = s_sem_neg, **rv)

        return rvs
    
    def solve_analogy(self, abcd1 : "dict[str]|pd.Series[str]|list[str]", 
                        target_col = 'b', n_guesses : int = 15) -> "list[tuple[str,float]]":
        """Returns a list of best guesses (with cossim) for the specified analogy"""
        if type(abcd1) == list:
            if len(abcd1) == 4:
                abcd1 = dict(zip(list("abcd"), abcd1))
            else:
                raise ValueError("If abcd1 is a list, it must have len == 4")
        fmt = TARGET_ANALOGY[target_col]
        trivial_col, target_col, sem_neg_col, sem_pos_col = fmt
        
        s_trivial = abcd1[trivial_col]
        s_sem_pos = abcd1[sem_pos_col]
        s_sem_neg = abcd1[sem_neg_col]

        positive = [s_trivial, s_sem_pos]
        negative = [s_sem_neg]

        return self.em.payload.most_similar(positive = positive, negative = negative, topn = n_guesses)

    def _calc_all_offset_sims(self, abcd1 : "dict[str]|pd.Series[str]|list[str]", 
                        target_col = 'b') -> "list[float]":
        """Assesses how well all words in the vocab would do to solve the analogy via offset similarity
        Args:
            abcd1 ("dict[str]|pd.Series[str]|list[str]"): a list-like or dict-like collection of 4 keywords. 
                If dict-like, they should have the keys a,b,c,d.
            target_col (str): which of a,b,c,d is the target in the analogy? default: 'b'
        Returns: 
            cosine similarities between the semantic offset vector and all words in the model's vocab
        """
        if type(abcd1) == list:
            abcd1 = dict(zip(list("abcd"), abcd1))

        fmt = TARGET_ANALOGY[target_col]
        trivial_col, target_col, sem_neg_col, sem_pos_col = fmt
        
        s_trivial = abcd1[trivial_col]
        s_sem_pos = abcd1[sem_pos_col]
        s_sem_neg = abcd1[sem_neg_col]

        x_trivial = self.em[s_trivial]
        x_sem_pos = self.em[s_sem_pos]
        x_sem_neg = self.em[s_sem_neg]

        sem_offset_vec = x_sem_pos - x_sem_neg # the target offset vec. we are looking for most cossimilar offset
        target_offset_vecs = self.em.payload.vectors - x_trivial
        allsims = self.em.payload.cosine_similarities(sem_offset_vec, target_offset_vecs)

        return allsims
        

    def _calc_all_3CosAdd_sims(self, abcd1 : "dict[str]|pd.Series[str]|list[str]", 
                        target_col = 'b') -> "list[float]":
        """Assesses how well all words in the vocab would do to solve the analogy via 3CosAdd
        Args:
            abcd1 ("dict[str]|pd.Series[str]|list[str]"): a list-like or dict-like collection of 4 keywords. 
                If dict-like, they should have the keys a,b,c,d.
            target_col (str): which of a,b,c,d is the target in the analogy? default: 'b'
        Returns: 
            cosine similarities between the 3CosAdd guess and all words in the model's vocab
        """
        if type(abcd1) == list:
            abcd1 = dict(zip(list("abcd"), abcd1))

        fmt = TARGET_ANALOGY[target_col]
        trivial_col, target_col, sem_neg_col, sem_pos_col = fmt
        
        s_trivial = abcd1[trivial_col]
        s_sem_pos = abcd1[sem_pos_col]
        s_sem_neg = abcd1[sem_neg_col]

        x_trivial = self.em[s_trivial]
        x_sem_pos = self.em[s_sem_pos]
        x_sem_neg = self.em[s_sem_neg]

        # sem_offset_vec = x_sem_pos - x_sem_neg # the target offset vec. we are looking for most cossimilar offset
        # target_offset_vecs = self.em.payload.vectors - x_trivial
        # allsims = self.em.payload.cosine_similarities(sem_offset_vec, target_offset_vecs)

        sem_offset_vec = x_sem_pos - x_sem_neg # the target offset vec. we are looking for most cossimilar offset
        guessed_vec = x_trivial + sem_offset_vec
        vocab_vecs = self.em.payload.vectors # vectors for all words in vocab
        allsims = self.em.payload.cosine_similarities(guessed_vec, vocab_vecs)

        return allsims

    def _name_and_sort_vocab_scores(self, sims : "list[float]", prohibited_terms = None, metric_name : str = "fit", sorted = True) -> pd.DataFrame: 
        """Takes a list-like of scores for all words in model vocab, and returns it as a 
            named and (optionally sorted) pd.DataFrame.
        Args:
            sims (list-like of floats): 
                a list of scores (float) with length = number of words in model's vocab. 
            method_name (str):
                name of method that was used to determine fit. Used for labeling columnms. Default is "fit".
            sorted (bool): If True (default), resulting series is sorted by value (in descending order).
        Returns (pd.DataFrame[str,float, bool]):
            an (optionally sorted) pd.DataFrame with columns 'fit' score (float), 'valid' (bool) 
                and index (str) = vocab words"""
        if prohibited_terms is None:
            prohibited_terms = []

        valid = [word not in prohibited_terms for word in self.em.payload.index_to_key]
        simdf = pd.DataFrame({metric_name: sims, 'valid': valid}, index = self.em.payload.index_to_key)

        if sorted:
            simdf.sort_values(by = [metric_name], ascending=[False], inplace = True)
        return simdf
    
    def suggest_replacements(self, term : str, section : str = None, 
                                method = "PairDir",
                                target_col : str = 'b', 
                                prohibit_repeats : bool = True,
                                max_suggestions = 30) -> pd.Series:
        """Suggest replacement for `term` in the scale specified in `section`. This is done by solving
            all the analogies involving `term` for the term using `method`. 
            Args:
                term (str) : which term to attempt to substitute
                section (str, optional) : the section (scale) containing the target term. If there is only one such
                    section, this parameter can be omitted (None).
                method (str): How should replacements be identified? One of "PairDir" or "3CosAdd".
                target_col (str) : which column contains the term? (default: 'b')
                max_suggestions (int): how many suggestions to return at the end.
            Returns (Series) containing:
                index   : replacement terms
                values  : the average score among all the analogies that yielded this as a replacement term.
        """

        sim_lists = []
        analogs = self.get_analogies(term = term, section = section, target_cols = target_col)
        if len(analogs.index) == 0:
            raise ValueError(f"No matching analogies found for term {term} in section {section} (target col: {target_col})")
        else:
            antonym_pairs = [f"{term}:{anton}" for anton in analogs[TARGET_PAIRING[target_col]].unique()]
            logger.info(f"Found {len(analogs.index)} analogies with '{term}'. Anchor pair(s): {antonym_pairs} ")
        prohibited_terms = []
        for _, analog in analogs.iterrows():
            if method == "PairDir":
                sim_lists.append(self._calc_all_offset_sims(analog, target_col = target_col))
            elif method == "3CosAdd":
                sim_lists.append(self._calc_all_3CosAdd_sims(analog, target_col = target_col))
            else:
                raise ValueError(f"Don't know how to apply method: {method}")
            if prohibit_repeats:
                prohibited_terms += analog[:4].tolist()
        
        allsims = np.stack(sim_lists, axis = 0)
        avgsims = np.mean(allsims, axis = 0)
        topterms = self._name_and_sort_vocab_scores(sims = avgsims, metric_name= method, 
                                                    sorted = True, prohibited_terms=prohibited_terms)
        return topterms.iloc[:max_suggestions, :]

    def suggest_replacements_naive(self, term : str, section : str = None, 
                                target_col : str = 'b', n_guesses = 1500, max_suggestions = 15):
        """Suggest replacement for `term` in the scale specified in `section`. This is done by solving
            all the analogies involving `term` for the term, and averaging the top `n_guesses` candidates
            from each of these analogies to produce the returned dictionary.
            NOTE: suggest_replacements is likely generally better, as the name suggests.
            Args:
                term (str) : which term to attempt to substitute
                section (str, optional) : the section (scale) containing the target term. If there is only one such
                    section, this parameter can be omitted (None).
                target_col (str) : which column contains the term? (default: 'b')
                n_guesses (int) : how many guesses to produce for _each_ analogy. This should be high enough that
                    most suggestions have a frequency equal to the number of analogies - 1. (Default: 1500)
                max_suggestions (int): how many suggestions to return at the end.
            Returns (DataFrame) containing:
                row index   : replacement terms
                'freq'      : how many of the analogies produced this replacement term
                'avg_score' : the average score among all the analogies that yielded this as a replacement term.
        """

        targets = self.get_analogies(term = term, section = section, target_cols = target_col)

        guess_lists = []
        for i, target in targets.iterrows():
            guess_lists.append (self.solve_analogy(target, target_col = target_col, n_guesses = n_guesses))
        
        all_kwds = {}
        for gl in guess_lists:
            for guess in gl:
                kwd = guess[0]
                if kwd in all_kwds:
                    all_kwds[kwd] += [guess[1]]
                else:
                    all_kwds[kwd] = [guess[1]]

        res = {}
        for kwd in all_kwds:
            scores = all_kwds[kwd]
            res[kwd] = {'avg_score': np.mean(scores), 'freq' : len(scores)}

        rv = pd.DataFrame(res).T.sort_values(by = ['freq', 'avg_score'], ascending = [False, False])
        if (max_suggestions is not None) and len(rv.index) > max_suggestions:
            rv = rv.iloc[:max_suggestions,:]

        return rv

    def get_analogies(self, term : str = None, section : str = None, target_cols : "str|list[str]" = 'abcd') -> pd.DataFrame:
        """Get all the analogies from `section` containing `term` in any of the `target_cols`.
        Args:
            term (str): target term to match. If None, matches all the terms in section.
            section (str): target section (scale) to match. If None, matches all sections.
            target_cols (str or list[str]): which column(s) in 'abcd' to search for matches? Default: 'abcd' (all cols).
        Returns:
            pd.DataFrame containing matching columns
        """
        targets = self.abcd
        if section is not None:
            targets = targets.loc[targets['section'] == section]
        if term is not None:
            matches = []
            for target_col in target_cols:
                match = targets.loc[targets[target_col] == term]
                matches.append(match)
            targets = pd.concat(matches)
        return targets

    @staticmethod
    def calc_analogy_allstats(x_trivial : np.ndarray, x_sem_pos : np.ndarray, x_sem_neg : np.ndarray, x_target : np.ndarray, epsilon = 0.001):
        """Calculate how close our solution is to the target answer using all 3 metrics from Levy & Goldberg.
        Args:
            If solving a:b::c:d for target == b, b == a + (d - c), then
                    a = trivial, b = target, c = sem_neg, d = sem_pos
            x_trivial (np.ndarray): vector of the trivial guess
            x_sem_pos (np.ndarray): vector of the semantic positive word, 
            x_sem_neg (np.ndarray): vector of the semantic negative word
            x_target (np.ndarray): vector of the target word
            epsilon (float): used to prevent division by zero (see Levy and Goldberg 2014:175). Default (from L&G): 0.001
        """
        rvs = dict()
        def cossim01(v1, v2):
            """Cosine similarity remapped to (0,1) range for cossim_3CosMul, per Levy and Goldberg (2014): 175 fn 7."""
            return (cossim(v1,v2)+1)/2

        # 5/30/23: "tightness" --> "antonymy", "parallelism" --> "parallelism", "range" == "synonymy"
        rvs['antonymy'] = 0.5 * (cossim(x_trivial, x_target) + cossim(x_sem_pos, x_sem_neg)) # terms within same pair, a:b
        rvs['parallelism'] = cossim(x_sem_pos - x_sem_neg, x_target - x_trivial) # = PairDirection
        rvs['synonymy'] = 0.5 * (cossim(x_trivial, x_sem_neg) + cossim(x_target, x_sem_pos)) # terms on same scale, a:c
        rvs['contrast'] = 0.5 * (cossim(x_trivial, x_sem_pos) + cossim(x_target, x_sem_neg))  # diagonal (1-)distance a:d 
        #rvs['agbAdd'] = rvs['antonymy01'] + rvs['parallelism01'] - (2*rvs['span01'])
        #rvs['agbMul'] = (rvs['antonymy01'] * rvs['parallelism01'])/ (rvs['span01'])

        rvs['antonymy_diff'] = 0.5 * (cossim(x_trivial, x_target) - cossim(x_sem_pos, x_sem_neg)) # assymmetry a,b - c,d
        rvs['synonymy_diff'] = 0.5 * (cossim(x_trivial, x_sem_neg) - cossim(x_target, x_sem_pos))     # assymmetry a,c - b,d


        rvs['cossim_trivial'] = cossim(x_trivial, x_target)
        rvs['cossim_3CosAdd'] = cossim(x_trivial + x_sem_pos - x_sem_neg, x_target)
        rvs['cossim_3CosMul'] = cossim01(x_target, x_trivial) * cossim01(x_target,x_sem_pos) / (cossim01(x_target, x_sem_neg) + epsilon)
        rvs['cossim_PairDirection'] = cossim(x_sem_pos - x_sem_neg, x_target - x_trivial)
        
        return rvs

    @staticmethod
    def calc_analogy_angle(x_trivial, x_sem_pos, x_sem_neg, x_target):
        """Calculate how similar is the angle between (b - a) and (d - c).
        Args:
            If solving a:b::c:d for target == b, b == a + (d - c), then a is the trivial guess, d is them semantic positive, 
                    c is the semantic negative.
            x_trivial (np.ndarray): vector of the trivial guess (in a:__::c_d, this is a)
            x_sem_pos (np.ndarray): vector of the semantic positive word (in a:__::c_d, this is d)
            x_sem_neg (np.ndarray): vector of the semantic negative word (in a:__::c_d, this is c)
            x_target (np.ndarray): vector of the target word (in a:__::c_d, this is __)
        Returns (dict):
            Dictionary with results.
        """
        target_offset_vec = x_target - x_trivial
        sem_offset_vec = x_sem_pos - x_sem_neg

        rvs = {'cossim_angle' : cossim(sem_offset_vec, target_offset_vec)}
        return rvs
   

    def evaluate_all(self, sections : "str|list[str]" = None, algorithm = "allstats") -> "pd.DataFrame":
        """evaluate all analogies in a section.
        Args:
            sections (str or list[str] or None): name of section to analyze (str), or a regex that matches 
                section names (str), or a list(str) of section names. If None, evaluate all sections.
        Returns:
            pd.DataFrame containing the solutions / scores.
        """
        # initialize an empty list to store the results
        results = []
        
        # if sections is None, set it to a list of all unique section names
        if sections is None:
            sections = self.abcd['section'].unique()
        else:
            # if sections is a list of section names, convert it to a list of regular expressions that match those names
            sections = [fnmatch.translate(section) for section in sections]
        
        # filter the dataframe to only include rows with a section name that matches one of the regular expressions in the sections list
        df_filtered = self.abcd[self.abcd['section'].str.match('|'.join(sections))]
        
        def proc_row(row):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore') # the analogy evaluations generates lots of warnings that appear buggy because they cannot
                                                #  be suppressed with 'default' or 'module'
                                                #  /home/aboutyl/anaconda3/envs/py_latest/lib/python3.10/site-packages/scipy/spatial/distance.py:620: RuntimeWarning: invalid value encountered in float_scalars
                                                #     dist = 1.0 - uv / np.sqrt(uu * vv)                                                
                sol_within_dim = pd.Series(self.evaluate_analogy(row, fmt = "acbd", algorithm = algorithm))
                sol_within_dim = sol_within_dim.add_suffix("_chaff") # < what we need to cancel out
                sol_across_dim = pd.Series(self.evaluate_analogy(row, fmt = "abcd", algorithm = algorithm))
                return pd.concat([row, sol_within_dim, sol_across_dim])

        results = df_filtered.apply(proc_row, axis = 1)
        
        resdf = pd.DataFrame(results)
        resdf['freq_a'] = self.em.freq(list(resdf['a']))
        resdf['freq_b'] = self.em.freq(list(resdf['b']))
        resdf['freq_c'] = self.em.freq(list(resdf['c']))
        resdf['freq_d'] = self.em.freq(list(resdf['d']))      

        return resdf

# def summarize_res_angle(ser):
#     """Summarize the results of solving word analogies via algorithm=angle
#     Args:
#         ser (pd.Series or pd.DataFrame): A data structure containing the results of solving word analogies, with 
#             columns 'a', 'b', 'cossim_angle_chaff', 'cossim_angle'
#     Returns (pd.Series):
#         A pd.Series with results summary.
#     """
#     d = {}
#     d['num_analogies'] = len(ser['cossim_angle'])
#     d['unique_pairs'] = len(ser.groupby(['a','b']))
#     d['avg_sim']  = ser['cossim_angle'].mean()
#     d['avg_sim_chaff']  = ser['cossim_angle_chaff'].mean()
#     d['median_sim']  = ser['cossim_angle'].median()
#     d['median_sim_chaff']  = ser['cossim_angle_chaff'].median()
#     d['avg_freq'] = (ser['freq_a'] + ser['freq_b']).mean() / 2

#     return pd.Series(d)

def summarize_res(ser):
    """Summarize the results of solving word analogies via algorithm=allstats
    Args:
        ser (pd.Series or pd.DataFrame): A data structure containing the results of solving word analogies, with 
            columns 'a', 'b', 'cossim_angle_chaff', 'cossim_angle'
    Returns (pd.Series):
        A pd.Series with results summary.
    """
    d = {}
    d['num_analogies'] = len(ser['cossim_PairDirection'])
    d['unique_pairs'] = len(ser.groupby(['a','b']))

    d['PairDir']  = ser['cossim_PairDirection'].mean()
    # d['PairDir_chaff']  = ser['cossim_PairDirection_chaff'].mean()
    d['3CosAdd']  = ser['cossim_3CosAdd'].mean()
    d['3CosMul']  = ser['cossim_3CosMul'].mean()
    d['antonymy']  = ser['antonymy'].mean()
    # d['parallelism']  = ser['parallelism'].mean()
    # d['antonymy_diff']  = ser['antonymy_diff'].mean()
    # d['antonymy_absdiff']  = ser['antonymy_diff'].abs().mean()
    d['synonymy']  = ser['synonymy'].mean()    
    # d['synonymy_diff'] = ser['synonymy_diff'].mean()
    # d['synonymy_absdiff'] = ser['synonymy_diff'].abs().mean()
    d['contrast'] = ser['contrast'].mean()

    d['freq'] = (ser['freq_a'] + ser['freq_b']).mean() / 2
    # d['freq_diff_ab'] = (ser['freq_a'] - ser['freq_b']).mean() / 2
    d['logfreq'] = (np.log(ser['freq_a']) + np.log(ser['freq_b'])).mean() / 2
    d['logfreq_diff_ab'] = (np.log(ser['freq_a']) - np.log(ser['freq_b'])).mean() / 2

    return pd.Series(d)

def add_zscored_metric_summaries(df_summary : pd.DataFrame) -> pd.DataFrame:
    """Adds the columns z3avg (average of the 3 z-scored primary stats) and z3rank (its rank)
    Args:
        df_summary (pd.DataFrame): summary df produced by summarize_res 
    Returns:
        pd.DataFrame: a new dataframe with the added columns
    """
    df_summary = df_summary.copy()
    z3stats = [z(df_summary[col]) for col in ['PairDir', 'synonymy', 'antonymy']]
    zavg = [np.mean(row) for row in zip(*z3stats)]
    df_summary['z3avg'] = zavg
    logger.debug("[[[Debugging gen2_analogies.add_zscored_metric_summaries]]]")
    logger.debug(f"[[df_summary]]:\n {df_summary}")
    logger.debug(f"[[z3avg]]: {df_summary['z3avg']}\n[[ranks]]: {df_summary['z3avg']}")
    try:
        df_summary['z3rank'] = df_summary['z3avg'].rank(method='dense',ascending = True).astype(int)
    except pd.errors.IntCastingNaNError:
        df_summary['z3rank'] = np.nan
    return df_summary

def summarize_bysect(dfres: pd.DataFrame, sorted = False) -> pd.DataFrame:
    """Summarize the results of solving word analogies by section.
    Args:
        dfres (pd.DataFrame): A dataframe containing the results of solving word analogies, with 
            columns 'section', 'cossim_trivial', 'cossim_semantic'.
        sorted (bool): Whether to sort the result by z3rank. Default: False.
    Returns (pd.DataFrame):
        A dataframe containing one row of summary for each unique value of 'section'.
            See `summarize_res` (return value) for description of dataframe columns.
    """
    
    df_summary = dfres.groupby('section').apply(summarize_res)
    df_summary = add_zscored_metric_summaries(df_summary)
    if sorted:
        df_summary = df_summary.sort_values(by = 'z3rank', ascending = True)

    return df_summary


def summarize_byterm(dfres: pd.DataFrame, section : str = None, term : str = None, target_field = 'b') -> pd.DataFrame:
    """Summarize the results of analogy tests by section and term pair.
    Args:
        dfres (pd.DataFrame): A dataframe containing the results of solving word analogies, with (at least)
            columns 'section', 'a', 'b', 'c', 'd', 'cossim_trivial', 'cossim_semantic'.
        section (str or None): summarize only the specified section. If None (default), summarize all sections.
        term (str or None): summarize only the specified term. If None (default), summarize all terms.
        target_field (str): summarize by term in specified field (one of abcd). Default: 'b' (default analogy target).
    Returns:
        A dataframe containing one row of summary for each term in each section.
            See `summarize_res` (return value) for description of dataframe columns.
    """
    dfres = dfres.copy()
    if section is not None:
        dfres = dfres.loc[dfres['section'] == section]
    if term is not None:
        dfres = dfres.loc[dfres[target_field] == term]
    df_summary = dfres.groupby(['section', dfres[TARGET_PAIRING[target_field]], dfres[target_field]])
    df_summary = df_summary.apply(summarize_res)
    df_summary = add_zscored_metric_summaries(df_summary).sort_values(by = ['section', 'z3rank'], ascending = True)
    return df_summary