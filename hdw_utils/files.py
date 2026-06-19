from datetime import datetime
import pandas as pd
import pickle
import os
import string
import random
import glob

def loadpickle(fname : str, verbose : bool = True) -> object:
    """Read a pickled object from disk. Supports user-relative paths (~) and wildcards (*).
       If wildcard is supplied, this loads the most recent matching file. """
    from .logger import logger

    if "*" in fname: # wildcard
        list_of_files = glob.glob(fname) # * means all if need specific format then *.csv
        logger.info(f"Found {len(list_of_files)} matching files; loading most recent.")
        fname = max(list_of_files, key=os.path.getctime)

    fname = os.path.expanduser(fname)
    if verbose:
        logger.info("Reading pickled object from %s", fname)
    #with open(fname, 'rb') as f:
    #    return pickle.load(f)
    return pd.read_pickle(fname)  # pandas can read pickles too, and it handles DataFrames better

def savepickle(object, fname : str, verbose = True) -> None:
    """Pickle an object to disk."""
    from .logger import logger

    fname = os.path.expanduser(fname)
    if verbose:
        logger.info("Writing object to %s", fname)
    with open(fname, 'wb') as f:
        pickle.dump(object, f)


class Filename:
    # def __init__(self, path = "temp/", prefix1 = "", prefix2 = "", config = "",
    #             filetype = "", comment = "", suffix = "", extension = "",
    #             stamp_date = True, stamp_time = False):
    #     self.fields = {path : path, prefix1 : prefix1, prefix2 : prefix2, config : config,
    #                    filetype : filetype, suffix : suffix, extension : extension}

    @classmethod
    def datestamp(MyClass) -> str:
        """Create a filename-friendly datestamp string (like "07-12-23")"""
        now = datetime.now()
        res = now.strftime("%m-%d-%y")
        return res

    @staticmethod
    def timestamp(short=True) -> str:
        """Create a filename-friendly string time/datestamp.
         If short == True, includes seconds and dash between H and M like: 13-52-42_07-12-23
         If short == False, joins hours and minutes and drops seconds together like 1352_07-12-23"""
        now = datetime.now()
        if short:
            res = now.strftime("%H%M_%m-%d-%y")
        else:
            res = now.strftime("%H-%M-%S_%m-%d-%y")
        return res

    @staticmethod
    def randomSuffix(length=5,
                     alphabet=string.ascii_letters + string.digits) -> str:
        """Create a filename-friendly random alphanumeric string"""
        return ''.join(random.choice(alphabet) for _ in range(length))

    @staticmethod
    def normalize(value: str) -> str:
        """
        Normalizes string, removes non-alpha characters,
        and converts spaces to hyphens.
        Code adapted from Django's slugify().
        """
        import unicodedata
        import re
        value = unicodedata.normalize('NFKD', value)
        value = re.sub('[^\w\s-]', '', value).strip()
        value = re.sub('[-\s]+', '-', value)
        return value
