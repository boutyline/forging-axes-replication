"""
    Common functionality for canned axis-like collections with a vocab consisting of {term (str): <any representation>}
    Created by AGB on 10/19/22.
"""

from typing import Callable
import numpy as np

class CannedVocabMixin:
    """Common functionality for canned axis-like collections with a vocab consisting 
        of {term (str): <any representation>}
       Methods should only reference these members: .vocab and .transformLog"""

    def __init__(self, *args, **kwargs):
        """Since Mixins are not created directly, this method is not usually
           called during object construction.
           It is here to help intellisense identify class members."""
        try:
            self.vocab
            self.transformLog
        except NameError: # just to make sure we don't override it if defined elsewhere
            self.vocab = None
            self.transformLog = None

    def project(self, term: str, suppressErrors=False) -> float:
        """Args: term (str): target term
                  suppressErrors (bool, default: False): legacy parameter; ignored.
           Returns (float): cached projection of term"""
        try:
            return self.vocab[term]
        except KeyError:
            if suppressErrors:
                return np.nan
            else:
                raise KeyError("Term not in cached axis: {}".format(term))

    def project_all(self, terms: "list[str]", suppressErrors= True) -> "list[float]":
        return [self.project(term, suppressErrors=suppressErrors) for term in terms]

    def keys(self):
        return self.vocab.keys()

    def values(self):
        return list(self.vocab.values())

    def subsetByRule(self, FUN: Callable[[str, float], bool]):
        """Return new axis that contains only words where FUN(keyword, projection) is True"""
        newCache = {key: value for key,
                    value in self.vocab.items() if FUN(key, value)}
        newTransLog = {**self.transformLog, 'subsetted': True}

        newAxis = type(self).fromAxis(
            self, vocab=newCache, transformLog=newTransLog)

        return newAxis

    def subsetToWords(self, words: "list[str]"):
        """Returns a new canned axis that omits all words that area not in 'words'"""
        newCache = {key: value for key,
                    value in self.vocab.items() if key in words}
        newTransLog = {**self.transformLog, 'subsetted': True}

        newAxis = type(self).fromAxis(self, vocab=newCache, transformLog=newTransLog)

        return newAxis

    def getWordsInCommon(self, others):
        """Get list containing intersection of words cached in self and 
            others = [ax2,ax3,...]"""
        res = self.keys()
        for o in others:
            res = res & o.keys()
        return res
