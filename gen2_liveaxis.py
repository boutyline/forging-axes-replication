"""Classes for different kinds of "Live" axes-- that is, axes that look up terms 
   in an embedding as opposed to using cached projections.
   
   DEFAULT:
        Default live axis is Gen2LiveAxis. It constructs an axis between sets of left and right anchors,
        and uses cosine similarity for its similarity measure.
   CREATING OTHER KINDS OF AXES:
        Other types of axes should inherit from Gen2LiveAxis and override methods as appropriate:
        *  .calcAxisVector for different axis creation algorithms
        *  .projectVec for different similarity measures. 
        *  .__init__ can optionally be overloaded to flag this as a new transformation for logging purposes.
"""

import numpy as np
import pandas as pd

from sklearn import preprocessing
from sklearn.decomposition import PCA
from collections import OrderedDict

from hdw_utils.logger import make_module_logger
logger = make_module_logger("gen2_axis")

def normalize_vec(vec : np.array):
    """Normalizes a numpy array using sklearn.preprocessing.normalize."""
    return preprocessing.normalize(vec.reshape(1, -1), norm='l2', axis=1, copy=True, return_norm=False)[0]


class Gen2LiveAxis:
    """Represents an axis constructed within a particular embedding.
       Retains a live reference to the embedding that was used to create it.
       Lazy-estimates the axis projections when requested. """

    def __init__(
            self,
            em,
            leftAnchors: "dict[str,list[str]]" = None,
            rightAnchors: "dict[str,list[str]]" = None,
            anchorPairs: "dict[tuple[str,str],list[tuple[str,str]]]" = None,
            verbose=False,
            **axis_kwargs):
        """Constructor for Gen2Axis. Axis is built from an embedding and one or two sets of anchor keywords.
           Args:
                em (gen2_embedding.Gen2Embedding): single embedding to use for axis
                leftAnchors {endpointName(str): [anchorTerm1 (str), anchorTerm2 (str), ...]} or None:
                    a dictionary where the only key is the name of the left (positive) endpoint of the axis
                    and the only value is a list of left anchor terms. Overridden by anchorPairs if anchorPairs
                    is not None.
                rightAnchors: same as leftAnchors. Optional for one-endpoint axes
                anchorPairs: {(leftEndpointName(str), rightEndpointName(str)) : 
                    [(leftAnchor1 (str), rightAnchor1 (str)), (leftAnchor2 (str), rightAnchor2 (str)), ...]
                    a dictionary whose only key is a tuple containing the names for the left and right endpoints, 
                    respectively, and whose only value is a list of (leftAnchorTerm, rightAnchorTerm) pairs
                verbose (bool): if True, print debug information to screen
                **axis_kwargs: passed on to calcAxisVector
        """
        self.vocab = OrderedDict() # cache of {term:projection_vector}
        self.leftTerms = None
        self.rightTerms = None
        self.leftName = None
        self.rightName = None
        
        self.leftpt = None # set by configAxisVectors
        self.rightpt = None # (Note: derived classes may not set the .leftpt and .rightpt)
        self.axis = None


        self.stats = {}
        self._em = em
        self.verbose = verbose
        self.transformLog = self.makeBlankTransformLog()

        self._setTerms(anchorPairs=anchorPairs,
                       leftAnchors=leftAnchors,
                       rightAnchors=rightAnchors,
                       verbose = verbose)
        self._verifyAnchors()

        # self.configAxisVectors_old(leftTerms=self.leftTerms, rightTerms=self.rightTerms)
        self.configAxisVectors()

        if verbose:
            logger.success(f"Created axis: +({self.leftName}):{self.leftTerms} -({self.rightName}):{self.rightTerms}")

    @staticmethod
    def makeBlankTransformLog():
        return {
            "canned": False,
            "zScored": False,
            "subsetted": False,
            "euclideanDist": False,
            "oneEndpoint": False,
            "supportVector": False
        }

    def _setTerms(self, anchorPairs, leftAnchors, rightAnchors, verbose = False):
        """Sets anchor terms based on the provided dictionaries"""
        if verbose:
            logger.info(f"setting terms: anchorPairs={anchorPairs}, leftAnchors={leftAnchors}, rightAnchors={rightAnchors}")
        if anchorPairs is not None:
            names = list(anchorPairs.keys())[0]
            termPairs = list(anchorPairs.values())[0]
            unzipped = list(zip(*termPairs))
            self.leftName = names[0]
            self.rightName = names[1]
            self.leftTerms = unzipped[0]
            self.rightTerms = unzipped[1]
        else:
            self.leftName = list(leftAnchors.keys())[0]
            self.leftTerms = list(leftAnchors.values())[0]
            if rightAnchors is None:
                self.rightTerms = []
                self.rightName = ""
            if rightAnchors is not None:
                self.rightName = list(rightAnchors.keys())[0]
                self.rightTerms = list(rightAnchors.values())[0]

    def _verifyAnchors(self):
        """Verify that anchor terms are known, raising an error otherwise"""
        for t in list(self.leftTerms) + list(self.rightTerms):
            if t not in self.em.vocab:
                raise KeyError(
                    f'Axis word "{t}" not found in model vocabulary.')

    @property
    def name(self):
        if len(self.rightName):
            return f"+{self.leftName} -{self.rightName}"
        else:
            return f"+{self.leftName}"


    def configAxisVectors_old(self, leftTerms : list[str], rightTerms : list[str]) -> None:
        """Former default axis calculation method. 
        Calculates vector for axis from the normed average of leftTerms to the average of rightTerms."""
        leftvecs = [self.em[w] for w in leftTerms]
        leftpt = np.mean(leftvecs, axis=0)
        rightvecs = [self.em[w] for w in rightTerms]
        rightpt = np.mean(rightvecs, axis=0)
        newvec = leftpt - rightpt
        newvec_normed = preprocessing.normalize(newvec.reshape(1, -1),
                                  norm='l2',
                                  axis=1,
                                  copy=True,
                                  return_norm=False)[0]

        self.axis = newvec_normed


    def configAxisVectors(self, method : str = "default") -> None:
        """Sets the vectors for left endpoint (.leftpt), right endpoint (.rightpt), and the axis (.axis)
            using the method indicated in `method`.
            method (str): one of:
                * 'diff_of_means' (= 'mean_of_diffs') (= 'default')
                * 'diff_of_normed_means'
                * 'PCA_of_diffs'
        """
        self.stats["axis.method"] = "method"
        if method == "default" or method == "diff_of_means" or method == "mean_of_diffs":
            self._configAxisVectors__diff_of_means()
        elif method == "diff_of_normed_means":
            self._configAxisVectors__diff_of_normed_means()
        elif method == "PCA_of_diffs":
            self._configAxisVectors__PCA_of_diffs()
        else:
            raise ValueError(f"Unknown method : {method}")
        
    def _configAxisVectors__diff_of_means(self) -> None:
        """Default axis calculation method. 
        Calculates vector for axis from the average of self.leftTerms to the average of self.rightTerms, 
        saving these as self.leftpt and self.rightpt, and then sets self.axis to equal the normalized 
        difference between the leftpt and rightpt vectors."""
        leftvecs = [self.em[w] for w in self.leftTerms]
        self.leftpt = np.mean(leftvecs, axis=0)
        rightvecs = [self.em[w] for w in self.rightTerms]
        self.rightpt = np.mean(rightvecs, axis=0)
        newvec = self.leftpt - self.rightpt
        newvec_normed = normalize_vec(newvec)

        self.axis = newvec_normed

    def _configAxisVectors__diff_of_normed_means(self) -> None:
        """Calculates vector for axis from the normed average of self.leftTerms to the average of self.rightTerms, 
        saving these as self.leftpt and self.rightpt, and then sets self.axis to equal the normalized 
        difference between the leftpt and rightpt vectors."""
        leftvecs = [self.em[w] for w in self.leftTerms]
        self.leftpt = normalize_vec(np.mean(leftvecs, axis=0))
        rightvecs = [self.em[w] for w in self.rightTerms]
        self.rightpt = normalize_vec(np.mean(rightvecs, axis=0))
        newvec = self.leftpt - self.rightpt
        newvec_normed = normalize_vec(newvec)

        self.axis = newvec_normed

    def _configAxisVectors__PCA_of_diffs(self) -> None:
        # raise NotImplementedError("Requires testing and verification against source paper")
        diffs = [self.em[l] - self.em[r] for l,r in zip(self.leftTerms, self.rightTerms)].T
        pca1 = PCA(n_components=1)
        pc0 = pca1.fit(diffs)
        self.axis = normalize_vec(pc0)
        self.stats["PCA.explained_var_ratio"] = pca1.explained_variance_ratio_
        self.stats["PCA.N_samples"] = pca1.n_samples_
        self.stats["PCA.N_features"] = pca1.n_features_in_
        
    def __getitem__(self, term):
        """Synonym for projectTerm."""
        return self.project(term, suppressErrors=False)
      

    def project(self, term: str, suppressErrors=False) -> float:
        """Project a single term onto axis.
        Args:
            term (str): term to project
            suppressErrors (bool): if False (default), out-of-vocab errors raise KeyError.
                If True, they return np.nan
        Returns: projection (float)"""
        try: # see if we have a cached copy already
            x = self.vocab[term]
        except KeyError:
            try:
                vec = self.em[term]
                x = self.projectVec(vec)
                self.vocab[term] = x
            except KeyError:
                if suppressErrors == True:
                    return np.nan
                else:
                    raise KeyError(term)
        return x

    def projectVec(self, vec):
        """Project an arbitrary vector onto axis"""
        return np.dot(vec, self.axis)

    def project_all(self,
                    terms: "list[str]",
                    suppressErrors=True) -> "list[float]":
        """Project all the terms, returning a list of projection scores"""
        return [
            self.project(term, suppressErrors=suppressErrors) for term in terms
        ]

    def projectAll(self,
                   terms: "list[str]",
                   suppressErrors=True) -> "pd.Series":
        """Project all the terms, returning a Series of projection scores that's indexed by keyword"""
        projs = [
            self.project(term, suppressErrors=suppressErrors) for term in terms
        ]
        return pd.Series(projs, index=terms)

    @property
    def em(self):
        """Accessor to parent embedding."""
        return self._em

    @property
    def metadata(self):
        """Accessor to embedding metadata"""
        return self.em.metadata

    def canned(self, canAll=True):
        """Create a canned axis object from this one's cache.
           To cache to DB, use self.canned().saveToDb(dbpath, name)"""
        from gen2_axis import Gen2Axis  # to avoid circular imports
        if canAll:
            for w in self.em.vocab:
                self.project(w)
        return Gen2Axis.fromAxis(self)

    # def _words_to_ndarray(self, words : "list[str]") -> np.ndarray:
    #     """Look up each of N word in 'words' in d-dimensional embedding and return an N X d ndarray of their vecs"""
    #     vecs = [self.em[word] for word in words]
    #     return np.stack(vecs)


class Gen2OneEndpointAxis(Gen2LiveAxis):
    """Axis with only a single (left) endpoint."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transformLog['oneEndpoint'] = True

    @property
    def name(self):
        return f"+{self.leftName}"

    def configAxisVectors(self):
        """The 'axis' here is the average of self.leftTerms' locations"""
        vecs = [self.em[w] for w in self.leftTerms]
        if not vecs:
            raise ValueError('No axis terms were in the vocabulary!')
        newvec = np.average(vecs, axis=0)
        return normalize_vec(newvec)


class Gen2EuclideanAxis(Gen2LiveAxis):
    """Axis where similarity == negative L2 norm of difference between vec and axis ==  -||vec-axis||_2.
       See `projectVec` method.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transformLog['euclideanDist'] = True

    def projectVec(self, vec):
        """Project an arbitrary vector onto axis using -||vec-axis||_2"""
        diff = np.subtract(vec, self.axis)
        return -np.linalg.norm(diff, ord = 2)
