"""Methods for handling sets of keyword scales which could be used to construct axes, analogies, etc.
Refactored from analogies.py on 2/10/23 by AGB."""

from gen2_analogies import Analogies, summarize_bysect
from gen2_anchors import AnchorSet
import pandas as pd
import numpy as np
from hdw_utils.logger import make_module_logger
from gen2_embedding import Gen2Embedding
logger = make_module_logger("gen2_scales")

from gen2_scale_fmt import ANCHOR_POS_COL, ANCHOR_NEG_COL, SECTION_COL, \
      OTHER_TAGS, COLUMN_ORDER


class ScaleSet:
    """A class for representing a set of keyword scales to construct a set of axes.
    This class can convert these to (sets of) Analogies via .get_analogies, or to axes via .construct_axis.
    """

    def __init__(self,
                 df: pd.DataFrame,
                 em: Gen2Embedding = None,
                 description: str = "",
                 make_easy_tags=True,
                 assign_pair_ids=True,
                 assign_morph_ids=True,
                 change_log: "list[str]" = None):
        """Args:
            df: data frame with the scales. This should contain at least the columns
                ANCHOR_POS_COL, ANCHOR_NEG_COL, and SECTION_COL (and optionally TAG_COL and MORPH_COL). 
                The data frame is copied.
            em (Gen2Embedding or None): embedding for word vectors. Default : None.
                Note that an embedding is not necessary if the object is just used
                to keep track of scales, but needed for constructing axes. It is also passed on
                to created Analogy objects. 
            transform_log (list[str]): log of changes that happened to this scale set (each entry is a string)
            description (str): description of scale set (default: "")
        """
        if change_log is None:
            change_log = []

        self.df = df.copy()
        self.change_log = change_log.copy()
        self.description = description
        self.em = em
        if make_easy_tags:
            self.make_easy_tags()
        if assign_pair_ids:
            self.assign_pair_ids()
        if assign_morph_ids:
            self.assign_morph_ids()

    def make_easy_tags(self) -> None:
        """Create a column called "easytag" (or overwrite one if it exists).
        This column has simplified tag & morph names.
        If the scaleset has an 'easytag' column but no 'tag' column, it will create a 'tag' and 'morph' column."""
        if 'tag' in self.df.columns:
            # Create easytag column
            self.df['easytag'] = self.df['tag'].apply(
                lambda x: 'other' if x in OTHER_TAGS else x)
            # Append 'M' if morph is True
            self.df.loc[self.df['morph'],
                        'easytag'] = self.df.loc[self.df['morph'],
                                                 'easytag'] + 'M'
        elif 'easytag' in self.df.columns:
            # If easytag already exists, create 'tag' and 'morph' columns
            self.df['tag'] = self.df['easytag'].apply(
                lambda x: x[:-1] if x.endswith('M') else x)
            self.df['morph'] = self.df['easytag'].apply(
                lambda x: x.endswith('M'))
        else:
            raise ValueError(
                "ScaleSet must have either 'tag' or 'easytag' column to create easy tags."
            )

    def append(
            self,
            other: "ScaleSet",
            description: str = "",
            expand_log: "list[str] | str " = "Appended scale set"
    ) -> "ScaleSet":
        """Append another scaleset to a copy of this one, returning the new ScaleSet.
            Args:
                other (ScaleSet): the other ScaleSet to join
                description (str; default: ""): string describing this scale set
                expand_log: "list[str] | str" = a string or list of strings to append to the log of the newly
                    created scaleset. Default: "Appended scale set". (If None, then nothing is appended.)
            Returns (ScaleSet):
                A new ScaleSet with entries from both scalesets."""
        if isinstance(other, ScaleSet):
            joint_df = pd.concat([self.df, other.df])
            if description is None:
                description = self.description
            newset = ScaleSet(df=joint_df,
                              em=self.em,
                              description=self.description,
                              change_log=self.change_log)
            newset.append_log(expand_log)
        else:
            raise TypeError(f"Can only append a ScaleSet to another ScaleSet.")

    def copy(self, expand_log: "list[str] | str" = None) -> "ScaleSet":
        """Makes a copy of the current scale set. It gets a new data frame for the scales, and
            an independent change log that continues the old change log. It still remains
            attached to the same embedding.
           Args:
                expand_log (list[str] | str"): entry or entries to append to log (None if nothing to append).
           Returns:
                new ScaleSet object 
            """
        newset = ScaleSet(df=self.df,
                          em=self.em,
                          description=self.description,
                          change_log=self.change_log,
                          make_easy_tags=False,
                          assign_pair_ids=False,
                          assign_morph_ids=False)
        newset.append_log(expand_log)
        return newset

    def append_log(self, tolog: "str|list[str]"):
        """Appends to the end of the log.
        Args:
            tolog (str|list[str]): statements to appended to the end of the change_log. 
                Can be a list of statements (list[str]) or a single statement (str).
                If None, then nothing happens
        """
        if tolog is None:
            pass  # Do nothing if we get a "None"
        else:
            if type(tolog) == str:
                tolog = [tolog]
            self.change_log.append(tolog)

    def replace_term(self,
                     old: str,
                     new: str,
                     section: str = None,
                     target_cols: "list[str]" = None,
                     verbose=True) -> "ScaleSet":
        """Creates a new scale set where the term `old` is repalced with `new` term in `target_cols` in `section`.
        Args:
            old (str): term to replace
            new (str): replacement for term
            section (str): which section (scale) should the replacements be in? If None (default), all sections.
            target_cols (list[str]): which columns to do replacements in? if None (default), both ANCHOR_POS_COL
                and ANCHOR_NEG_COL are replaced.
            verbose (True): if True, info will be printed to the screen.
        Returns (ScaleSet):
            New scaleset with specified replacements.
        Raises (ValueError):
            If no matches are found, raises ValueError
        """
        newset = self.copy()
        df = newset.df
        n_matches = []
        if target_cols is None:
            target_cols = [ANCHOR_POS_COL, ANCHOR_NEG_COL]

        for target_col in target_cols:
            if section is None:
                n_matches += [len(df.loc[df[target_col] == old, target_col])]
                df.loc[df[target_col] == old, target_col] = new
            else:
                n_matches += [
                    len(df.loc[(df[target_col] == old) &
                               (df[SECTION_COL] == section), target_col])
                ]
                df.loc[(df[target_col] == old) & (df[SECTION_COL] == section),
                       target_col] = new

        if np.sum(n_matches) == 0:
            raise ValueError(
                f"Could not find any analogies with '{old}' in columns {list(target_cols)} of section {section}."
            )

        changedic = {c: n for c, n in zip(target_cols, n_matches)}
        logstr = f"Replaced '{old}' ==> '{new}' : made {np.sum(n_matches)} replacements ({changedic})'."
        if verbose:
            logger.success(logstr)
        newset.append_log(logstr)

        return newset

    def drop_extra_columns(self, also_keep=None) -> "ScaleSet":
        """Drops all columns that are not necessary for scale experiments.
        Optionally, drops 
        Args:
            also_keep (list[str]): additional columns to keep. Default (None) will keep only
                ["pair_id","morph_id","dimension","anchor_pos","anchor_neg","easytag"].
        Returns:
            New ScaleSet with only the specified columns.
        """
        tokeep = [
            "pair_id", "morph_id", "dimension", "anchor_pos", "anchor_neg",
            "easytag"
        ]
        if also_keep is not None:
            tokeep += also_keep
        newset = self.copy()
        newset.df = newset.df[tokeep]
        return newset

    def pprint(self, to_xlsx: str = None):
        """Returns a pretty-printable, styled scale set dataframe including information on morph IDs/origins, 
             blue bg for morphs, warning and yellow bg to check iffy morphs, 
             and red color coding for anchors repeated within same set.
            Args:
                to_xlsx (str): if specified, writes the styled dataframe to an xlsx file instead of returning it.
            Returns:
                pd.io.formats.style.Styler | None: 
                    if to_xlsx is None, returns styled dataframe. Otherwise returns None.
        """
        newset = self.copy()
        newset.mark_duplicate_anchors()
        styled_df = newset._style_morph_src_df(newset.df)
        if to_xlsx is None:
            return styled_df
        else:
            styled_df.to_excel(to_xlsx, engine='openpyxl', index=False)
            logger.info(f"Pretty-printed formatted scale set to {to_xlsx}.")

    @staticmethod
    def _style_morph_src_df(morph_src_df: pd.DataFrame):
        """Returns a styled copy of the morph src df"""

        # Function to highlight rows based on conditions
        def highlight_morph(row):
            if row['morph']:
                if pd.isna(row['warn']) or row['warn'] == '':
                    styles = ['background-color: lightblue' for _ in row]
                else:
                    styles = ['background-color: yellow' for _ in row]
            else:
                styles = ['background-color: none' for _ in row]

            styles = pd.Series(styles, index=row.index)
            if row['duplicate_pos']:
                styles[
                    ANCHOR_POS_COL] = styles[ANCHOR_POS_COL] + "; color: red"
            if row['duplicate_neg']:
                styles[
                    ANCHOR_NEG_COL] = styles[ANCHOR_NEG_COL] + "; color: red"

            return styles

        styled_df = morph_src_df.style.apply(highlight_morph, axis=1)
        return styled_df

    def count_pairs(self,
                    section: str = None,
                    term: str = None,
                    target_cols: "list[str]" = None) -> int:
        """Returns the count of term pairs in specified section (if any) containing specified term (if any).
           If term and section are both None, returns overall count of term pairs.
           Args:
                section (str): which section (scale) should the pairs be in? If None (default), all sections.
                term (str): which term should the counted pairs contain? If None, count all pairs.
                target_cols (list[str]): which columns to search for term? if None (default), both ANCHOR_POS_COL
                    and ANCHOR_NEG_COL are searched.
           Returns (int):
                Count of term pairs that match condition (if one is specified); otherwise, count of all term pairs"""

        df = self.df
        n_matches = 0
        if target_cols is None:
            target_cols = [ANCHOR_POS_COL, ANCHOR_NEG_COL]

        if section is None:
            df = df
        else:
            df = df.loc[df[SECTION_COL] == section]

        if term is None:
            n_matches = len(df)
        else:
            for target_col in target_cols:
                n_matches += len(df.loc[df[target_col] == term])

        return n_matches

    def delete_analogies(self,
                         term: str,
                         section: str = None,
                         target_cols: "list[str]" = None,
                         verbose=True) -> "ScaleSet":
        """Delete all the analogies that feature `term` in `target_cols` in `section`.
        Args:
            term (str): term to match for deletion
            section (str): which section (scale) should the deletions be in? If None (default), all sections.
            target_cols (list[str]): which columns to search for `term`? if None (default), both ANCHOR_POS_COL
                and ANCHOR_NEG_COL are searched.
            verbose (True): if True, info will be printed to the screen.
        Returns (ScaleSet):
            New scaleset with specified deletions.
        Raises (ValueError):
            If no matches are found, raises ValueError
            """
        newset = self.copy()
        n_matches = []
        if target_cols is None:  # if cols unspecified, look in both anchor cols
            target_cols = [ANCHOR_POS_COL, ANCHOR_NEG_COL]

        for target_col in target_cols:
            if section is None:  # if section(scale name) is unspecified, just look across all sections
                cur_matches = newset.df.loc[newset.df[target_col] ==
                                            term].index
            else:
                cur_matches = newset.df.loc[(newset.df[target_col] == term) & (
                    newset.df[SECTION_COL] == section)].index
            n_matches += [len(cur_matches)]
            if len(cur_matches) > 0:  # delete the analogies if we matched any
                newset.df = newset.df.drop(cur_matches)

        if np.sum(n_matches) == 0:
            raise ValueError(
                f"Could not find any analogies with term '{term}' in columns {list(target_cols)} of section {section}."
            )

        logstr = f"Deleted analogies with '{term}' : there were {n_matches} matches in columns '{list(target_cols)}'."
        newset.append_log(logstr)
        if verbose:
            logger.success(logstr)
        return newset

    def check_valid(self, vocab=None) -> list[bool]:
        """For each term pair, determine if both words are in the vocab.
        Args:
            vocab (list-like): a list of all valid words. If None, self.em.vocab is used instead.
        Returns (list[bool]):
            List of False iff one or more terms in analogy is out of vocab, True otherwise"""

        if vocab is None:
            vocab = self.em.vocab

        is_row_valid = lambda row: np.all([el in vocab for el in row])
        return self.df[[ANCHOR_POS_COL, ANCHOR_NEG_COL]].apply(is_row_valid,
                                                               raw=True,
                                                               axis=1)

    def drop_invalid(self, vocab=None) -> "ScaleSet":
        """ Drops all the invalid anchor pairs, returning a new scale set (see `check_valid`)
        Args:
            See `check_valid`
        Returns:
            New ScaleSet with invalid terms dropped.
        """
        newset = self.copy()
        valid = newset.check_valid(vocab=vocab)

        #logger.info(f"OOV: dropping {np.sum(valid == False)} out of {len(valid)} analogies.")
        if (np.sum(valid == False) > 0):
            logstr = f"Dropping {np.sum(valid == False)} out of {len(valid)} pairs because they are OOV."
            logger.info(logstr)
            newset.df = newset.df.loc[valid]
            newset.df = newset.df.reset_index(drop=True)
            newset.append_log(logstr)
        else:
            logger.success(
                f"All terms in all {len(valid)} anchor pairs are valid.")

        return newset

    def get_section_names(self):
        """Return all the section (scale) names in this scale set."""
        return self.df[SECTION_COL].unique()

    def drop_sections(self, sections: "list[str]", **kwargs) -> "ScaleSet":
        """Creates a new ScaleSet which contains only the sections (scales) not listed in `sections`). 
            Equivalent to subset_to_sections with invert_subset = True. 
            See `self.subset_to_sections` for parameters and return values.
        """
        return self.subset_to_sections(sections=sections,
                                       invert_subset=True,
                                       **kwargs)

    def subset_to_sections(self,
                           sections: "list[str]",
                           invert_subset: bool = False,
                           verbose=True) -> "ScaleSet":
        """Creates a new ScaleSet which contains only the sections (scales) listed in `sections`).
        Args:
            * sections (list[str]): list of section names to keep. These matches values in self.df[SECTION_COL].
            * invert_subset (bool, default : False): if True, drops everything EXCEPT the specified sections instead.
            * verbose (bool): should the subset operation be logged? (default: True)
        Returns:
            New ScaleSet containing only the specified sections
        """
        newset = self.copy()
        if invert_subset:
            newset.df = newset.df.loc[
                ~newset.df[SECTION_COL].isin(sections),
            ]
        else:
            newset.df = newset.df.loc[
                newset.df[SECTION_COL].isin(sections),
            ]
        newset.df = newset.df.reset_index()

        logstr = f"Deleted sections {'in' if invert_subset else 'not in'} {sections}. Original rows: {len(self.df)}; final rows: {len(newset.df)}."
        newset.append_log(logstr)
        if verbose:
            print(logstr)
        return newset

    def get_easytags(self):
        """Return all the unique tag & morph combos for this scale set."""
        return self.df['easytag'].unique()

    def subset_by_easytag(self,
                          easytags: list[str] = None,
                          verbose=True) -> "ScaleSet":
        """Creates a new ScaleSet which contains only the anchor pairs with matching tags and morph values.
        Args:
            * easytags (list[str]): list of easytags to keep. These matches values in self.df['easytag'].
        Returns:
            New ScaleSet containing only the specified sections
        """
        newset = self.copy()
        if easytags is not None:
            if isinstance(easytags, str):
                easytags = [easytags]
            newset.df = newset.df.loc[newset.df['easytag'].isin(easytags)]
        newset.df = newset.df.reset_index()
        logstr = f"Subset to tags in {easytags}). "
        logstr += f"Original rows: {len(self.df)}; final rows: {len(newset.df)}."
        newset.append_log(logstr)
        if verbose:
            print(logstr)
        return newset

    @classmethod
    def from_csv(MyClass,
                 fname: str,
                 em=None,
                 description: str = "",
                 exclude_scales: list[str] = None,
                 to_lower: bool = True,
                 make_easy_tags: bool = True,
                 assign_morph_ids: bool = True):
        """Create a scale set from a CSV.
        Args:
            fname (str): path to csv
            em (gen2_embedding.Gen2Embedding): embedding (to be passed downstream to Analogies object). Default None.
            description (str): description of this analogy set
            exclude_scales (list[str]): list of section names to exclude from the scale set. Default None.
            to_lower (bool): whether to convert ANCHOR_POS_COL and ANCHOR_NEG_COL to lowercase. Default False.
        Returns
            An instance of this class with data from specified csv.
        """
        df = pd.read_csv(fname, comment="#", skip_blank_lines=True)
        df = df.dropna(subset=[ANCHOR_POS_COL, ANCHOR_NEG_COL])

        if exclude_scales is not None:
            for scale in exclude_scales:
                if scale not in df[SECTION_COL].unique():
                    raise ValueError(
                        f"Trying to exclude a non-existant scale: {scale}")
            df = df[~df[SECTION_COL].isin(exclude_scales)]
            logger.info(
                f"Excluded {len(exclude_scales)} scales from the scale set ({exclude_scales})."
            )

        if to_lower:
            df[ANCHOR_POS_COL] = df[ANCHOR_POS_COL].str.lower()
            df[ANCHOR_NEG_COL] = df[ANCHOR_NEG_COL].str.lower()

        return MyClass(df=df, description=description, em=em, make_easy_tags=make_easy_tags, assign_morph_ids=assign_morph_ids)

    def to_csv(self, fname: str):
        """Write the analogies to disk as a CSV."""
        self.df.to_csv(fname, index=False)

    def _get_anchors_sect(self, section: str) -> "tuple[list[str],list[str]]":
        """Returns lists of left and right anchors for scale in specified section"""
        df = self.df.loc[self.df[SECTION_COL] == section]
        leftTerms = list(df[ANCHOR_POS_COL])
        rightTerms = list(df[ANCHOR_NEG_COL])
        return (leftTerms, rightTerms)

    def get_anchor_sets(self) -> "dict[str, AnchorSet]":
        """Get a dict of anchor sets for stats calculations."""
        sections = self.df[SECTION_COL]
        asets = {}
        for section in sections.unique():
            dfsection = self.df.loc[self.df[SECTION_COL] == section]
            asets[section] = AnchorSet(dfsection, em=self.em)
        return asets

    def get_anchor_set(self, name) -> "dict[str, AnchorSet]":
        """Get a dict of anchor sets for stats calculations."""
        dfsection = self.df.loc[self.df[SECTION_COL] == name]
        if len(dfsection) == 0:
            raise ValueError(f"No anchor set found with name {name}")
        return AnchorSet(dfsection, em=self.em)

    def assign_pair_ids(self) -> None:
        """Adds a pair_id : str column, assigning short names to anchor pairs via shorten_dimname plus an index.
        """
        short_dimname = self.df[SECTION_COL].apply(shorten_dimname)
        if len(self.df[SECTION_COL].unique()) != len(short_dimname.unique()):
            raise ValueError(
                "Could not assign anchor pair IDs: some scales have the same shortened name."
            )
        self.df['pair_id'] = self.df.groupby(short_dimname).cumcount()
        self.df['pair_id'] = short_dimname + ":" + self.df['pair_id'].astype(
            str)
        if len(self.df['pair_id'].unique()) != len(self.df):
            logger.error(
                "Error assigning anchor pair IDs: some pairs have repeated id."
            )
        else:
            logger.success(
                f"Assigned {len(self.df)} unique pair IDs to {len(self.df[SECTION_COL].unique())} scales."
            )

    def assign_morph_ids(
            self,
            inplace=True,
            min_overlap=3,
            assign_new_pair_ids: bool = False) -> None | pd.DataFrame:
        """
        Assigns morph_id, orig_pos, orig_neg, and warning columns to self.df. If inplace = True,
        this overwrites self.df. Otherwise an expanded copy of self.df is returned.

        Note:
            For each row i where morph = False, select all rows immediately following it with morph = True.
            For each selected row j, find the longest_shared_substring between i's and j's anchor_pos and anchor_neg.
            If the length of the longest shared substring is less than 3, set the warning column to "VERIFY_ORIGIN"
                UNLESS the status column is "OKAY" (in which case the warning column is set to "OKAY").
        
        Args:
            inplace (bool; default: True): if True, modifies self.df in place. Otherwise, returns a copy of self.df.
            min_overlap (int; default: 3): minimum length of shared substring req between source and morphed anchors 
                (if this is violated, warn is set to "VERIFY_ORIGIN".
            assign_new_pair_ids (bool; default: False): if True, assigns new pair IDs to the anchors before 
                assigning morph IDs.

        Returns:
            if inplace = True, returns None (modifies self.df instead).
            else, returns pd.DataFrame: 
                a copy of self.df with added/relaced 'morph_id', 'orig_pos', 'orig_neg', and 'warn' columns. 
                'morph_id' for morphs, contains id for source anchor pair (or equals pair_id if morph = False).
                'orig_pos' and 'orig_neg' indicate the longest shared substring between the source and morphed anchors. 
                    (if morph=False, these are blank)
                'warn' indicates whether the result should be hand-verified (VERIFY_ORIGIN).
        """
        if assign_new_pair_ids:
            self.assign_pair_ids()

        pos_result = [None] * len(self.df)
        neg_result = [None] * len(self.df)
        morph_id = [None] * len(self.df)
        warning = [""] * len(self.df)

        # assign morph_id, orig_pos, orig_neg, and warnings
        for i in range(len(self.df)):
            if self.df.iloc[i]['morph'] == False:
                morph_id[i] = self.df.iloc[i]['pair_id']
                for j in range(i + 1, len(self.df)):
                    if self.df.iloc[j]['morph'] == True:
                        pos_result[j] = longest_shared_substring(
                            self.df.iloc[i]['anchor_pos'],
                            self.df.iloc[j]['anchor_pos'])
                        neg_result[j] = longest_shared_substring(
                            self.df.iloc[i]['anchor_neg'],
                            self.df.iloc[j]['anchor_neg'])
                        morph_id[j] = self.df.iloc[i]['pair_id']
                        if len(pos_result[j]) < 3 or len(
                                neg_result[j]) < min_overlap:
                            if self.df.iloc[j]['status'] == 'OKAY':
                                warning[j] = "OKAY"
                            else:
                                warning[j] = "VERIFY_ORIGIN"
                    else:
                        break
        newdf = pd.DataFrame(
            {
                "morph_id": morph_id,
                "orig_pos": pos_result,
                "orig_neg": neg_result,
                "warn": warning
            },
            index=self.df.index)

        # concatenate and overwrite old copies of newdf columns
        self_df_subs = self.df[[
            col for col in self.df.columns if col not in newdf.columns
        ]]
        newdf = pd.concat([newdf, self_df_subs], axis=1)
        newdf = newdf.reset_index(drop=True)

        # now reorder the columns
        neworder = [col for col in COLUMN_ORDER if col in newdf.columns]
        unknown_cols = [col for col in newdf.columns if col not in neworder]
        if len(unknown_cols) > 0:
            logger.warning(
                f"Unknown columns found in the DataFrame: {unknown_cols}.")
        neworder += unknown_cols
        newdf = newdf[neworder]

        if inplace:
            self.df = newdf
        else:
            return newdf

    def mark_duplicate_anchors(self):
        """
        Marks the duplicate anchors (in-place in self.df).
        """
        # Flag duplicates for anchor_pos within each section
        self.df['duplicate_pos'] = self.df.groupby(SECTION_COL)[
            ANCHOR_POS_COL].transform(lambda x: x.duplicated(keep=False))

        # Flag duplicates for anchor_neg within each section
        self.df['duplicate_neg'] = self.df.groupby(SECTION_COL)[
            ANCHOR_NEG_COL].transform(lambda x: x.duplicated(keep=False))

    def get_analogies(self, include_inverses: bool = True) -> Analogies:
        """Returns an analogy dataframe for all the scales in this set.
        Args:
            include_inverses (bool): if True, include both a:b::c:d and b:a::d:c (these produce the same cossim scores).
        Returns:
            Analogies object containing all the analogies for all of the scales.
        """

        sections = self.df[SECTION_COL]
        analogs = []
        for section in sections.unique():
            analogs.append(
                self.get_analogy_df_sect(section=section,
                                         include_inverses=include_inverses))
        return Analogies(pd.concat(analogs), em=self.em)

    def get_analogy_df_sect(self,
                            section: str,
                            include_inverses: bool = True) -> pd.DataFrame:
        """Returns all analogies for scale in `section` in the form leftTerm[i]:rightTerm[i]::leftTerm[j]:rightTerm[j].
        (These are the "wheat" analogies for the scale)
        Args:
            section (str): section of set to convert to analogies.
            include_inverses (bool): if True, include both a:b::c:d and c:d::a:b (these produce the same cossim scores).
        Returns:
            Analogies with same format as expected by the Analogies class.
        Intended usage: 
            `ans = Analogies(scaleset.get_analogies_sect(mysection))`
        """
        df = self.df.loc[self.df[SECTION_COL] == section]

        analogies = []
        leftTerms = list(df[ANCHOR_POS_COL])
        rightTerms = list(df[ANCHOR_NEG_COL])

        for i, a1 in enumerate(leftTerms[:-1]):
            for j_offset, a2 in enumerate(leftTerms[i + 1:]):
                b1 = rightTerms[i]
                b2 = rightTerms[i + j_offset + 1]
                analogies.append({
                    'a': a1,
                    'b': b1,
                    'c': a2,
                    'd': b2,
                    'section': section
                })
                if include_inverses:
                    analogies.append({
                        'a': a2,
                        'b': b2,
                        'c': a1,
                        'd': b1,
                        'section': section
                    })
        return pd.DataFrame(analogies)

    def construct_axis(self,
                       section: str,
                       posEndpointName: str = None,
                       negEndpointName: str = None,
                       imputeEndpointNames: bool = True,
                       can=False,
                       return_plane=False,
                       **kwargs) -> "gen2_liveaxis.Gen2LiveAxis":
        """Construct axis from keywords specified in `section`
        Args:
            section (str): section of keywords to use
            posEndpointName (str): name of the positive (left) endpoint. If None (default), 
                both endpoints are named automatically (see `imputeEndpointNames`.
            negEndpointName (str): name of the negative (right) endpoint. 
                If None (default), posEndpointName must also be None.
            imputeEndpointNames (bool): if True (default) and the section name contains a dash, e.g., "square-rounded",
                then the endpoint names are set to the words on the left and right of the dash ("square","rounded").
                If False, then the endpoint names are simply "{section}_pos" and "{section}_neg"
            can (bool): should the axis be canned? See gen2_embedding.Gen2Embedding.constructAxis for details.
            return_plane (bool): if False (default), returns an axis. If True, returns a plane instead.
            **kwargs: passed to self.em.constructAxis.
        Return value (gen2_liveaxis.Gen2LiveAxis): an axis for the specified section. Note that 
        """
        df = self.df.loc[self.df[SECTION_COL] == section]
        if df.empty:
            raise ValueError(f"Scale set does not contain section: {section}")

        leftTerms = list(df[ANCHOR_POS_COL])
        rightTerms = list(df[ANCHOR_NEG_COL])
        if posEndpointName is None:
            if imputeEndpointNames and "-" in section:
                posEndpointName, negEndpointName = section.split("-")
            else:
                posEndpointName = section + "_pos"
                negEndpointName = section + "_neg"
        leftAnchors = {posEndpointName: leftTerms}
        rightAnchors = {negEndpointName: rightTerms}

        if return_plane:
            return self.em.constructPlane(leftAnchors=leftAnchors,
                                          rightAnchors=rightAnchors,
                                          canned=can,
                                          **kwargs)
        else:
            return self.em.constructAxis(leftAnchors=leftAnchors,
                                         rightAnchors=rightAnchors,
                                         can=can,
                                         **kwargs)

    def corr_human_validation(self,
                              valdata: "pd.DataFrame | dict[pd.Series]",
                              targetScales: "list[str]" = None,
                              verbose: bool = True,
                              **axis_kwargs) -> "dict[str,float]":
        """
        Calculate the correlations between our scales' projections and human estimates of association.
        Args:
            valdata (pd.DataFrame | dict[pd.Series]): validation data, in one of two formats
                1) a dataframe where columns are scale names and index is keywords (target terms)
                2) a dictionary of series, where keys are scale names and valdata[KEY].index is keywords
            targetScales (list[str] or None): which human ratings to process? Each scale should match a 
                key (or column name) in valdata and a section in `self`. 
                If None (default), then targetScales = valdf.get_section_names()
            verbose (bool): if True (default), print the results to screen
            **axis_kwargs: keyword args to pass on to construct_axis (and perhaps eventually on to axis constructor)
        Returns:
            dict[str,float]: dictionary of section:corr containing corr(our_projections, human_associations)
        """
        valcorrs = {}
        if targetScales is None:
            targetScales = self.get_section_names()
        for section in targetScales:
            try:
                if verbose:
                    logger.info(f"Testing scale: {section} with {self.em._metadata.get('name', 'unnamed')} embedding.... ")
                ax = self.construct_axis(section=section, **axis_kwargs)
                try:
                    keywords = valdata.get(section).index
                except AttributeError as ae:
                    errmsg = f"No validation data found for section {section}"
                    raise ValueError(errmsg)
                projs = ax.projectAll(keywords)
                corr = valdata.get(section).corr(projs)
                if verbose:
                    argstr = "" if len(
                        axis_kwargs) == 0 else f" Args: {axis_kwargs}."
                    logger.info(
                        f"===> Scale: {section}. Targets : {len(keywords)}.{argstr} Accuracy=corr(proj,human): {corr}"
                    )
                valcorrs[section] = corr
            except ValueError as ve:  # axis not found
                valcorrs[section] = np.nan
                logger.error(ve)
            except KeyError as ke:  # likely OOV
                valcorrs[section] = np.nan
                logger.error(ke)

        return valcorrs

    def evaluate_quality_old(
            self, valdata: "pd.DataFrame | dict[pd.Series]") -> pd.DataFrame:
        """OLD/INEFFICIENT IMPLEMENTATION (left here for reference):
        Evaluate the quality of the axes in this data using all known measures of axis quality,
        and calculate the correlation between these measures and human validation scores

        Args:
            valdata ("pd.DataFrame | dict[pd.Series]"): Validation dataset. See `self.corr_human_validation`.
        Returns:
            pd.DataFrame : Dataframe where rows are individual scales in set and columns are quality metrics.
        """
        ans = self.get_analogies(include_inverses=True)
        res = ans.evaluate_all()
        ressumm = summarize_bysect(res)
        valcorrs = self.corr_human_validation(valdata=valdata)
        ressumm['corr_axis_human'] = valcorrs
        ressumm = ressumm.reset_index()  # so the scale name becomes a column

        logger.debug(
            f"About to return from evaluate_quality call (ressumm dim: {(len(ressumm.index), len(ressumm.columns))})"
        )
        return ressumm

    def calc_scale_stats(self) -> pd.DataFrame:
        """Returns a dataframe with per-anchor-set statistics"""
        anchos = self.get_anchor_sets()
        res = {scale: ancho.get_stats() for scale, ancho in anchos.items()}
        ressumm = pd.DataFrame.from_dict(res).T
        return ressumm

    def calc_anchor_pair_stats(self, **stat_kwargs) -> pd.DataFrame:
        """Returns a dataframe with per-anchor-pair statistics"""
        anchos = self.get_anchor_sets()
        pairstats = {
            scale: pd.DataFrame(ancho.calc_anchor_pair_stats(includeAnchorNames = True, **stat_kwargs))
            for scale, ancho in anchos.items()
        }

        combined_df = pd.concat(pairstats, names=['dimension']).reset_index(level=0).reset_index(drop=True)
        return combined_df       


    def evaluate_quality(self, valdata: "pd.DataFrame | dict[pd.Series]",
                         **axis_kwargs) -> pd.DataFrame:
        """Efficiently evaluate the quality of the axes in this data using all known measures of axis quality,
        and calculate the correlation between these measures and human validation scores
        Args:
            valdata ("pd.DataFrame | dict[pd.Series]"): Validation dataset. See `self.corr_human_validation`.
            **axis_kwargs: keyword args to pass to corr_human_validation (these get passed on 
                        to construct_axis and perhaps eventually the axis constructor)

        Returns:
            pd.DataFrame : Dataframe where rows are individual scales in set and columns are quality metrics.
        """
        ressumm = self.calc_scale_stats()

        valcorrs = self.corr_human_validation(valdata=valdata, **axis_kwargs)
        ressumm['corr_axis_human'] = valcorrs
        ressumm.reset_index(inplace=True, names=["section"])

        logger.debug(
            f"About to return from evaluate_quality call (ressumm dim: {(len(ressumm.index), len(ressumm.columns))})"
        )
        return ressumm



def shorten_dimname(dimname: str) -> str:
    """
    Shortens the given dimension name according to the specified rules.
    
    Args:
        dimname (str): The dimension name to shorten.
    
    Returns:
        str: The shortened dimension name.
    """
    if len(dimname) == 1:
        return dimname
    elif '-' in dimname:
        parts = dimname.split('-')
        if len(parts) == 2:
            first_part, second_part = parts
            if len(first_part) > 1 and len(second_part) > 1:
                return f"{first_part[:2]}-{second_part[:2]}"
    return f"{dimname[:2]}"

def longest_shared_substring(str1, str2):
    """
    Finds the longest shared substring between two strings.
    
    Args:
        str1 (str): The first string.
        str2 (str): The second string.
    
    Returns:
        str: The longest shared substring.
    """
    m = len(str1)
    n = len(str2)
    lcsuff = [[0] * (n + 1) for _ in range(m + 1)]
    length = 0  # Length of the longest common substring
    end_pos = 0  # Ending position of the longest common substring in str1

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if str1[i - 1] == str2[j - 1]:
                lcsuff[i][j] = lcsuff[i - 1][j - 1] + 1
                if lcsuff[i][j] > length:
                    length = lcsuff[i][j]
                    end_pos = i
            else:
                lcsuff[i][j] = 0

    longest_substring = str1[end_pos - length:end_pos]
    return longest_substring
