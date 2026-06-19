"""Database for holding trained w2v models.
    Original author: Devin Cornell (2020).
    Refactored by Andrei Boutyline on 9/21/22.
"""
from doctable import DocTableLegacy
import gensim

from hdw_utils.logger import make_module_logger
from hdw_utils.timer import TimerFactory

logger = make_module_logger("modelDb")
Timer = TimerFactory(log=logger)

sqlite_datetime = "(strftime('%Y-%m-%d %H:%M:%S:%s','now', 'localtime'))"


class ModelDb(DocTableLegacy):
    """Storage for embeddings we estimate from our corpus."""
    def __init__(self, fname : str, make_new_db = False):
        '''
            Args:
                fname (str): fname is the name of the sqlite database that will be used for instances of this class.
                make_new_db (bool, default: False): should a new db file be created if one does not exist already?
        '''
        self.tabname = 'wtv_models'
        super().__init__(
            fname = fname, 
            tabname = self.tabname, 
            colschema = (
                # primary key
                'id integer primary key autoincrement',
                
                # training corpora settings
                'start_year INTEGER',   # first year for embedding (inclusive)
                'end_year INTEGER',     # last year for embedding (inclusive)
                'bsid INTEGER',         # bootstrap ID. -1 if corpus was not bootstrapped.
                'stackid INTEGER',      # stacks are re-estimates of embedding w/ identical data. 0 if not stacked.
                
                # for convenience--the year "nickname" of the range
                'year_name INTEGER',
                
                # the dict of parameters used to train the model
                'training_config BLOB',
                
                # trained model 
                'model BLOB',

                # plain-text name, description, and creation log (both optional)
                'name VARCHAR DEFAULT ""',        
                'description VARCHAR DEFAULT ""', 
                'creation_log VARCHAR DEFAULT ""',

                # timestamps
                'lastupdate datetime DEFAULT {}'.format(sqlite_datetime),
                'created datetime DEFAULT {}'.format(sqlite_datetime),
            ),
            persistent_conn=False, # make new connection on every query
            check_schema = False,
            constraints = (
                'UNIQUE(start_year,end_year,bsid,stackid)',
            ),
            make_new_db=make_new_db)

        # with stackid
        self.query('create index if not exists idx10 on {}({})'
                   ''.format(self.tabname, 'start_year, end_year, bsid, stackid'))
        
        self.query('create index if not exists idx11 on {}({})'
                   ''.format(self.tabname, 'year_name, bsid, stackid'))
        
        self.query('create index if not exists idx12 on {}({})'
                   ''.format(self.tabname, 'bsid'))
        
        self.query('create index if not exists idx13 on {}({})'
                   ''.format(self.tabname, 'stackid'))

        self.query('create index if not exists idx14 on {}({})'
                   ''.format(self.tabname, 'year_name'))
        
        logger.debug(f"Initialized model database at {fname}")
        
    
    def get_model(self, start_year, end_year, bsid = -1, stackid = 0):
        wstr = ('start_year=="{}" AND '
            'end_year=="{}" AND bsid="{}" AND '
            'stackid == "stackid"'
            '').format(start_year,end_year,bsid,stackid)
            
        df = self.getdf(sel=['model',],where=wstr, verbose=False)
        if df.shape[0] == 0:
            raise KeyError('No models where found with the specified '
                'params ({} to {}, bsid={}, stackid={})'
                ''.format(start_year, end_year, bsid, stackid))
            
        # will always return one (or raise exception on none) bc of
        #   uniqueness constraint on db.
        return df.loc[0,'model']

    def add_model(self, model, start_year, end_year, year_name, bsid = 0, stackid = -1, config = None, 
            creation_log="", name="", description=""):
        db_entry = {'model': model, 
                                'start_year': start_year,
                                'end_year':end_year,
                                'year_name':year_name,
                                'bsid':bsid,
                                'stackid': stackid,
                                'training_config':config,
                                'creation_log': creation_log,
                                'name' : name,
                                'description' : description}
        self.add(db_entry, ifnotunique='replace')

        # truncate for output only (we've already stored in db)
        if len(db_entry['creation_log']) > 200:
            db_entry['creation_log'] = db_entry['creation_log'][:200] + " ..."
        logger.success(f"Added new model to db: {db_entry}")
        

    def add_model_from_files(self, model_fname: str, creation_log_fname: str, start_year: int, 
                                end_year : int = None, year_name: int = None, 
                                vocab_fname: str = None,
                                bsid = -1, stackid = 0,
                                config={}, name="", description=""):
        """Add trained model from text file (and optionally log file)
           Args: 
                modefname (str): filename (with relative path) to file containing model in GenSim C text vector file format.
                start_year (int): first year of data used to train embedding.
                creation_log_fname (str): name of logfile containing model training information. 
                    The logfile will be read and stored in db as creation_log (varchar).
                    If None, a blank line is stored instead. 
                end_year (int, default : None): last year of data used to train embedding. 
                    If None (default), end_year = start_year + 9
                year_name (int, default : None): a single-number way of referring to this embedding. 
                    If None (default), year_name = start_year 
                vocab_fname (str, Default: None): File path to the vocabulary.Word counts, if it exists.
                    If None (default), ignore.  
                    (This file is created if save_word2vec_format was called with fvocab parameter.)
                bsid (int, Default: -1): bootstrap id (e.g., index of resample). 
                    If not boostrapped, set to -1 (default).
                stackid (int, Default: 0): stack id (index of reestimation with identical params).
                    If not stacked, set to 0 (default)
                config (dict, Default: {}): dictionary of parameters used to train the model (optional)
                name (str, default: ""): short plain-text name used to describe the model (optional)
                description (str, default: ""): longer plain-text description of model (optional)
                """
        if year_name is None:
            year_name = start_year

        if end_year is None:
            end_year = start_year + 9

        if creation_log_fname is None:
            creation_log = ""
        else:
            with open(creation_log_fname, mode="rt") as f:
                creation_log = f.read()

        with Timer(f"Reading w2v model from {model_fname}"):
            model = gensim.models.KeyedVectors.load_word2vec_format(fname = model_fname, fvocab = vocab_fname, 
                binary = False)
        
        self.add_model(model = model, start_year = start_year, end_year = end_year, year_name = year_name,
            bsid = bsid, stackid = stackid, config = config, creation_log = creation_log, 
            name = name, description = description)