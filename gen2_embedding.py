"""
Gen2Embedding wraps a single GenSim embedding (representing one decade or other time period).
"""
from gensim.models import KeyedVectors
import gensim
from packaging import version

from gen2_model_db import ModelDb
import gen2_liveaxis
import scipy
import numpy as np
from typing import KeysView
from hdw_utils.timer import TimerFactory

from hdw_utils.logger import make_module_logger
logger = make_module_logger("gen2_embedding")
Timer = TimerFactory(log = logger)

def cossim(v1 : "list[float]", v2 : "list[float]"):
    """Calculates cosine similarity between two vectors using scipy.
    Args:
        v1 (list[float]): first vector
        v2 (list[float]): second vector
    Returns (float):
        Cosine similarity
    """
    return 1-scipy.spatial.distance.cosine(v1, v2)


class Gen2Embedding:
    """A wrapper for a single gensim embedding"""

    def __init__(self,
                 payload=None,
                 year: int = None,
                 startYear: int = None,
                 endYear: int = None,
                 normalize=True,
                 metadata={}):
        """
        Creates an Gen2Embedding that wraps a 3rd party embedding payload.
        payload: payload to wrap -- e.g., a GenSim model.
        """
        self.payload = payload
        self.year = year
        self.startYear = startYear
        self.endYear = endYear
        self.normalized = False
        self._metadata = metadata
        if normalize:
            self.normalize()

    @classmethod
    def loadYearDb(cls,
                   dbpath,
                   year=None,
                   startYear=None,
                   endYear=None,
                   bootstrapIndex=-1,
                   stackIndex=0):
        """
        Factory method: reads embedding from db and returns Gen2Embedding. 
        Caller can supply either:
            year: the titular year for the time period, e.g. 1940 = (1930,1949) or 
            startYear, endYear: time period endpoints, e.g., 1930, 1949
        """

        if startYear is None or endYear is None:
            startYear = year - 10
            endYear = year + 9

        if year is None:
            year = startYear + 10

        bmdb = ModelDb(dbpath, make_new_db=False)

        payload = bmdb.get_model(start_year=startYear,
                                 end_year=endYear,
                                 bsid=bootstrapIndex,
                                 stackid=stackIndex)
        newself = cls(payload=payload,
                      year=year,
                      startYear=startYear,
                      endYear=endYear,
                      metadata={
                          'embeddingDbPath': dbpath,
                          'startYear': startYear,
                          'endYear': endYear,
                          'bootstrapIndex': bootstrapIndex,
                          'stackIndex': stackIndex,
                          'name': None
                      })
        return newself

    def represent(self, key):
        return self.__getitem__(key)

    def constructAxis(self,
                      method=None,
                      can=True,
                      **axis_kwargs) -> "gen2_liveaxis.Gen2LiveAxis":
        """
        Wrapper for Gen2Axis constructor.
        Args:
            method (str, type, or None) : str specifying type of axis, an axis class from gen2_liveaxis, or None.
                        If None (default): auto-detect based on parameters
                        "mean" == Gen2LiveAxis: each endpt is mean of its keywords 
                        "one_endpoint" == Gen2OneEndpointAxis: there is only a left endpoint at mean of its keywords)
            can (bool): if True (default), return a CannedAxis and destroy the LiveAxis; if False, return LiveAxis.
            **axis_kwargs: passed on to axis constructor. See gen2_liveaxis.Gen2LiveAxis for params.
        Returns:
            an Axis if can==True, else a LiveAxis
        """
        verbose = axis_kwargs.get("verbose", False)

        AxisClass = None
        if method is None:
            if "leftAnchors" in axis_kwargs.keys():
                if "rightAnchors" in axis_kwargs.keys():
                    if verbose:
                        logger.info("Constructing two-endpoint axis (auto-detected)")
                    AxisClass = gen2_liveaxis.Gen2LiveAxis
                else:
                    if verbose:
                        logger.info("Constructing one-endpoint axis (auto-detected)")
                    AxisClass = gen2_liveaxis.Gen2OneEndpointAxis
            else:
                if verbose:
                    logger.info("Constructing two-endpoint axis (auto-detected)")
                AxisClass = gen2_liveaxis.Gen2LiveAxis
        elif type(method) == str:
            if method == "one_endpoint":
                AxisClass = gen2_liveaxis.Gen2OneEndpointAxis
            elif method == "euclidean" or method == "l2-norm":
                AxisClass = gen2_liveaxis.Gen2EuclideanAxis
                if verbose:
                    logger.info("Constructing axis using negative Euclidean distance (-l2_norm)")
            else: # all other strings
                AxisClass = gen2_liveaxis.Gen2LiveAxis
                axis_kwargs['method'] = method
                if verbose:
                    logger.info(f"Constructing axis using base class with method = {method}")
        else:
            AxisClass = method
        newAxis = AxisClass(em=self, **axis_kwargs)
        if can:
            return newAxis.canned(canAll=True)
        else:
            return newAxis

    def normalize(self) -> None:
        """Normalizes all the word vectors (in place). Returns None."""
        self.payload.fill_norms(force=True)
        self.payload.unit_normalize_all()

    def apply(self, FUN):
        """Apply function to the embedding payload."""
        return FUN(self.payload)

    def getWordsInCommon(self, others: "list[Gen2Embedding]") -> KeysView:
        """Get list containing intersection of words between vocabs of self and others
           Args:    
                others (list): list of other embeddings--[em2,em3,...]
           Returns (dict_keys[str]): A KeysView of words in common to all embeddings."""
        res = set(self.vocab)
        for o in others:
            res = res & set(o.vocab)
        return res

    def subsetToWords(self, words: "list[str]") -> "Gen2MaskedEmbedding":
        """Returns a new embedding that masks all words that are not in 'words'"""
        return Gen2MaskedEmbedding(srcEm=self, vocabToInclude=words)

    @property
    def metadata(self):
        return self._metadata

    @classmethod
    def loadW2vFormat(MyClass,
                      path: str,
                      binary: bool = True,
                      keyedVectors: bool = True,
                      year: int = 0,
                      startYear: int = 0,
                      endYear: int = 0,
                      metadata: dict = None,
                      **kwargs) -> "Gen2Embedding":
        """
        Reads payload from disk and returns wrapped object. Factory method.
        Supported formats:
            GenSim KeyedVectors (`keyedVectors` = True, default), 
            FastText (same parameters as GenSim KeyedVectors), 
            original word2vec binary (`keyedVectors` = False, `binary` = True), 
            original word2vec text (`keyedVectors` = False, `binary` = False)
        Args:
            path : path to file
            binary : whether the file is in binary w2v format. ignored if keyedVectors = True.
            year : embedding metadata: single-number year to name the embedding. Default: 0.
            startYear : embedding metadata: first year of data in embedding. Default: 0.
            endYear : embedding metadata: last year of data in embedding. Default: 0.
            metadata: misc embedding metadata (dict). Default: None.
            keyedVectors: is the file in GenSim's KeyedVectors format? Default: True.
            **kwargs: passed to Gensim's load function
        Returns:
            New instance of this class (MyClass)
        """
        if keyedVectors:
            payload = KeyedVectors.load(path, **kwargs)
        else:
            payload = KeyedVectors.load_word2vec_format(path,
                                                        binary=binary,
                                                        **kwargs)

        try:  # if the keyed vectors have an extra wrapping around them, keep only the vectors.
            payload = payload.wv
        except:
            pass

        if metadata is None:
            metadata={
                    'embeddingDbPath': path,
                    'startYear': startYear,
                    'endYear': endYear,
                    'bootstrapIndex': None,
                    'stackIndex': None,
                    'name': None
                      }


        em = MyClass(payload=payload,
                     year=year,
                     startYear=startYear,
                     endYear=endYear,
                     metadata=metadata)
        return em

    def __getitem__(self, key):
        try:
            item = self.payload[key]
        except KeyError:
            raise KeyError(key, self.year)

        return item

    def closest(self, kwd, n=10):
        return self.payload.wv.most_similar(kwd, topn=n)

    def similarity(self, kwd1, kwd2):
        #return self.payload.wv.similarity(kwd1, kwd2)
        #return self.payload.wv.similarity(kwd1, kwd2)
        raise NotImplementedError(
            "gen2em.similarity requires testing before use (switched from wv to scipy)"
        )
        import scipy
        v1 = self.represent(kwd1)
        v2 = self.represent(kwd2)
        return cossim(v1, v2)

    @property
    def vocab(self):
        if version.parse(gensim.__version__) < version.parse("4.0.0"):
            return self.payload.wv.vocab.keys()  # fomr gensim < 4.0
        else:
            return self.payload.key_to_index.keys()

    def freq(self,
             terms: "list[str]" = None,
             suppressErrors: bool = True) -> "list[int]":
        """Return the word frequencies for all the terms in `terms`.
            Args:
                terms (list[str] or None): list of target terms. If None, returns freqs for all known terms.
                suppressErrors (bool): what to do in case of out-of-vocab terms. 
                    If True (default), OOV terms are returned with the freq np.nan.
                    If False, OOV terms result in a KeyError
            Returns (list[int]):
                List containing number of times specified terms occurred in the corpus."""
        return [
            self._freq_term_w2v(k, suppressErrors=suppressErrors)
            for k in terms
        ]

    def freq_known(self, terms: "list[str]" = None) -> "dict[str,int]":
        """Return the word frequencies for all the terms in `terms`, or for all known terms if None. OOV terms are omitted.
            NOTE: This means out-of-vocab terms in `terms` are simply omitted.
            Args:
                terms (list[str] or None): list of target terms. If None, returns freqs for all known terms.
            Returns (dict[str,int]):
                Dict containing number of times specified terms occurred in the corpus, with OOV terms omitted."""
        if terms is None:
            return {k: self._freq_term_w2v(k) for k in self.vocab}
        else:
            return {
                k: self._freq_term_w2v(k)
                for k in self.vocab if k in terms
            }

    def _freq_term_w2v(self, term: str, suppressErrors=False) -> int:
        """Helper: get the frequency of term in corpus from GenSim w2v model. Compatible with gensim 3 and gensim 4.
            Args:
                term(str): target term
                suppressErrors(bool): if True, then OOV terms return nan. If False (default), they raise a KeyError.
            Returns (int):
                freq of occurrences for `term`
        """
        if suppressErrors and term not in self.vocab:
            logger.debug(f"Requested word frequency for missing term: {term}")
            return np.nan
        else:
            if version.parse(gensim.__version__) < version.parse("4.0.0"):
                return self.payload.wv.vocab[term].count
            else:  # gensim 4+
                return self.payload.get_vecattr(term, "count")

class Gen2MaskedEmbedding(Gen2Embedding):
    """Embedding with some of the vocab 'masked' from use.
       (workaround for the fact that GenSim does not support dropping KeyedVectors)"""
    def __init__(self, srcEm, vocabToInclude=None, vocabToExclude=[]):
        self.payload = srcEm.payload
        self.year = srcEm.year
        self.startYear = srcEm.startYear
        self.endYear = srcEm.endYear
        self._metadata = srcEm.metadata

        allvoc = srcEm.vocab

        if vocabToInclude is None:
            self._vocab = allvoc.copy() # start with models's vocab
        else: # start with vocabToInclude, but verify it's in model's vocab
            self._vocab = [key for key in vocabToInclude if key in allvoc]

        if len(vocabToExclude) > 0: # exclude if requested
            self._vocab = [key for key in vocabToInclude if key not in vocabToExclude]
        self._vocab = dict.fromkeys(self._vocab) # a 2000x speedup over using a list

    def __getitem__(self, key):
        if key in self.vocab:
            return self.payload[key]
        else:
            yearstr = "" if self.year is None else f", {self.year}"
            raise KeyError(f"Item not in masked embedding: {key}{yearstr}")

    @property
    def vocab(self):
        return self._vocab

    def freq(self, terms=None):
        """Return the word freqs for all the terms in `terms` (skipping those not in model), or for all known terms if None"""
        if terms is None:
            return {k: self._freq_term_w2v(k) for k in self.vocab}
        else:
            return {k: self._freq_term_w2v(k) for k in self.vocab if k in terms}
