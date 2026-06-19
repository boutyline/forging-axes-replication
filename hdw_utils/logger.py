"""Basic logging handler for hugedw. 

    This module defines a default `logging.Logger` object (`logger`) and allows
    creation of custom ones using make_module_logger.

    USAGE:
        To create a custom child logger (preferred):
            ```
            from hdw_utils.logger import make_module_logger
            logger = make_module_logger(modulename = "<mymodule>")
            ```
        Alternately, you can just use the main logger object defined here (not recommended):
            ```
            from hdw_utils.logger import logger
            ```
        In either case, you can write time-stamped messages to screen and log file via:
        ```
            logger.debug("ascii.handler is None")   # for extra detailed info that shouldn't be screen printed
            logger.info("Success!")                 # for general status messages
            logger.error("Does not compute! Does not compute!") # for errors
        ```
        You can also create a bare logger for easy writing of persistent files via make_bare_logger.


Created by AGB - 12-9-18."""

import logging 
import time
import traceback
import os
import sys
#from xml.etree.ElementInclude import FatalIncludeError
#from .log_symbols import LogSymbols
from .log_symbols import LogSymbols
from .files import Filename
import textwrap
import shutil

"""Re-exporting all the logging importance levels"""
DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
FATAL = logging.FATAL
CRITICAL = logging.CRITICAL

MAIN_LOGGER_NAME = "hdw"
DEFAULT_LOGGER_DIR = "temp/log/"

### MOST COMMONLY USED METHOD ###

def make_module_logger(modulename : str) -> "MyModuleLogger":
    """Make a module-level logger that is a child of the main logger
       Args:
            modulename : name of your module or script (to identify in log messages)
       Returns:
            a fully configured instance of logging.Logger.
       Usage examples:
            See module docstring above. 
       NOTE: This is the recommended way to create a logger for your module/script."""
    logg = logging.getLogger(f"{MAIN_LOGGER_NAME}.{modulename}")
    return MyModuleLogger(logg, None)

def make_bare_logger(name : str, filename: str, outdir = DEFAULT_LOGGER_DIR, level = DEBUG, overwrite = False
                     ) -> logging.Logger:
    """Make a logger that logs strictly the information sent to it, with no added metadata.
       This logger does NOT dispatch to the main logger.
       Args:
            name (str): name of logger to create (or return if it exists)
            filename (str): name of output file for logger without path
            outdir (str): where to place the logfile (default: DEFAULT_LOGGER_DIR)
            level : level for the logger (default: DEBUG)
            overwrite (bool): should log file be overwritten (True) or appended (False)
       Returns:
            A logging.Logger instance for the newly created bare logger.
       """
    logger = logging.getLogger(name)
    if overwrite:
        mode = "w"
    else:
        mode = "a"
    if not len(logger.handlers):
        logger.setLevel(DEBUG)
        
        logfile = os.path.join(outdir, filename)
        fh = logging.FileHandler(logfile, mode = mode)
        fh.setLevel(level)
        fh.setFormatter(BareFormatter())
        
        logger.addHandler(fh)
    return logger

"""new() is an alias for make_module_logger()"""
new = make_module_logger

#### Module logger class ###

class MyModuleLogger(logging.LoggerAdapter):
    """Custom logging adapter to enable module-level distinctions between loggers. Also adds success() and other calls."""
    def __init__(self, logger, extra: dict):
        super().__init__(logger, extra)
        self.extra_handlers = {}

    def make_unique_id(self) -> str:
        """Make a statistically unique execution id for logger. Note that the id includes the creation date.
           Returns (str):
                statistically unique alphanumeric string that's valid for filenames""" 
        return f"{Filename.randomSuffix(length = 6)}_{Filename.datestamp()}"

    def success(self, msg, *args, **kwargs):
        """
        Add log entry with custom status "success" (priority: info).
        """
        msg, kwargs = self.process(msg, kwargs)
        kwargs["extra"] = {"_success": True}
        self.logger.info(msg, *args, **kwargs)

    def timer(self, msg, *args, **kwargs):
        """
        Add log entry with custom status "timer" (priority: info).        
        """
        msg, kwargs = self.process(msg, kwargs)
        kwargs["extra"] = {"_timer": True}
        self.logger.info(msg, *args, **kwargs)
    
    def important(self, msg, *args, **kwargs):
        """
        Add log entry with custom status "important" (priority: info).        
        """
        msg, kwargs = self.process(msg, kwargs)
        kwargs["extra"] = {"_important": True}
        self.logger.info(msg, *args, **kwargs)


    def addUniqueLogfile(self, name : str, module_only : bool = False, level=INFO, 
                            outdir : str =DEFAULT_LOGGER_DIR, uniqueid : str = None, verbose : bool =True) -> str:
        """Add an extra logfile that is unique to this execution.
        Args:
            name (str): prefix for filename
            module_only (bool): whether the logfile receives outputs only from this child logger (True) 
                or from all children of the main logger (False)
            level: minimum level to log to this file
            outdir (str): directory where to place the new logfile
            uniqueid (str or None): If None (default), a new unique id is generated for this run. 
                Else, the str should contain the unique id used for this run. 
            verbose (bool): if True, announce logger creation to screen; if False (default), only to DEBUG loggers.
        Returns (str):
            a randomly generated unique ID that forms part of the logfile name"""
        if uniqueid is None:
            uniqueid = self.make_unique_id()
        logfile = os.path.join(outdir, f"{name}-{uniqueid}.log")
        fh = logging.FileHandler(logfile)
        fh.setLevel(level)
        fh.setFormatter(MyFormatter(for_screen = False))
        if module_only:
            self.logger.addHandler(fh)
        else:
            _main_logger.logger.addHandler(fh)
        
        msg = f"Using an additional unique logfile: {logfile}"
        if verbose:
            self.info(msg)
        else:
            self.debug(msg)

        self.extra_handlers[uniqueid] = (fh, logfile)
        return uniqueid
    
    def closeUniqueLogfile(self, uniqueid : str = None, module_only = False) -> None:
        """Close the unique logfile created by this MyModuleLogger instance's addUniqueLogfile. 
           If uniqueid is None, close all unique logfiles creaded bya this module logger.
        Args:
            uniqueid (str, optional): ID of log file to close. If None (default), close all unique logfiles created
                by this MyModuleLogger instance.
            module_only (bool): Same value as was passed to addUniqueLogfile. Default value (False) matches 
                addUniqueLogfile's default, so omit it here if it was omitted in addUniqueLogfile call.
        """
        if uniqueid is None:
            for id in self.extra_handlers.keys():
                self.closeUniqueLogfile(id)
        else:
            handler, logfilename = self.extra_handlers.pop(uniqueid)
            self.debug(f"Closing unique logfile at {logfilename}.")
            if module_only:
                self.logger.removeHandler(handler)
            else:
                _main_logger.logger.removeHandler(handler)
            handler.close()

###### Logging manager contexts #########

class NoLogging:
    """Context that disables all logging. If called with verbose = True, this event is itself logged to .debug.
    Usage:
        `with LoggingDisabled():
            [do stuff that you do not want to write to log]`
    """
    def __init__(self, verbose = False, reason : str = ""):
         self.verbose = verbose 
         self.reason = reason
    
    def __enter__(self):
       if self.verbose:
           logger.debug(f"Logging turned off. {'Reason: ' + self.reason if self.reason else ''}.")
       logging.disable(logging.CRITICAL) # disable all

    def __exit__(self, exit_type, exit_value, exit_traceback):
       logging.disable(logging.NOTSET) # reenable
       if self.verbose:
           logger.debug("Logging turned back on.")

class _NoHandlerLoggingBase:
    """The base class for disabling logging handlers. Use the derived classes instead."""
    def __init__(self, verbose = False):
         self.verbose = verbose 

    def __enter__(self):
        self.disabledHandlers = []

    def _disable_handlers(self, handler_names):
        hdwlog = logging.getLogger(MAIN_LOGGER_NAME)
        handlers = {h.name:h for h in hdwlog.handlers}
        if self.verbose:
            logger.debug(f"Logging disabled on handlers: {handler_names}")
        for handler_name in handler_names:
            hdwlog.removeHandler(handlers[handler_name])
            self.disabledHandlers.append(handlers[handler_name])

    def _reenable_handlers(self):
        hdwlog = logging.getLogger(MAIN_LOGGER_NAME)
        for disabledHandler in self.disabledHandlers:
            hdwlog.addHandler(disabledHandler)
        if self.verbose and len(self.disabledHandlers) > 0:
           logger.debug(f"Logging re-enabled on handlers: {self.disabledHandlers}")
        self.disabledHandles = []
           
    def __exit__(self, exit_type, exit_value, exit_traceback):
        self._reenable_handlers()

class NoScreenLogging(_NoHandlerLoggingBase):
    """Context without screen logging (stdout).
      Usage:
        `with NoScreenLogging():
            [do stuff that you do not want to log to screen]`
"""
    def __enter__(self):
        super().__enter__()
        self._disable_handlers(handler_names = ["stdout"])


class _QuietHandlerLoggingBase:
    """Base class for context that temp. sets handler to a different minimal level. Use derived classes instead."""
    def __init__(self, verbose = False, min_level = WARNING):
         """Args:
            verbose (bool): whether this context should itself log its status changes. Default: False
            min_level: the level to which the context should set the handler."""
         self.verbose = verbose 
         self.min_level = min_level

    def __enter__(self):
        self.alteredHandlers = []

    def _alter_handlers(self, handler_names):
        hdwlog = logging.getLogger(MAIN_LOGGER_NAME)
        handlers = {h.name:h for h in hdwlog.handlers}
        if self.verbose:
            logger.debug(f"Loglevel temp. changed on handlers {handler_names} to {self.min_level}")
        for handler_name in handler_names:
            oldLevel = handlers[handler_name].level
            handlers[handler_name].setLevel(self.min_level)
            self.alteredHandlers.append([handlers[handler_name], oldLevel])

    def _restore_handlers(self):
        for alteredHandler, origLevel in self.alteredHandlers:
            alteredHandler.setLevel(origLevel)
        if self.verbose and len(self.alteredHandlers) > 0:
           logger.debug(f"Logging level restored on handlers: {self.disabledHandlers}")
        self.alteredHandlers = []
           
    def __exit__(self, exit_type, exit_value, exit_traceback):
        self._restore_handlers()

class QuietScreenLogging(_QuietHandlerLoggingBase):
    """Context with quiet screen logging (stdout). Suppresses messages below WARNING (or specified level).
       Usage:
        `with QuietScreenLogging():
            [do stuff that you do not want to log to screen unless message loglevel >= WARNING]`
    """
    def __enter__(self):
        super().__enter__()
        self._alter_handlers(handler_names = ["stdout"])


############ supporting functions/classes ###########

class MyFormatter(logging.Formatter):
    """Custom formatter that includes less information with "info"-level entries and
        makes the output more machine-readable if for_screen = False."""
    def __init__(self, for_screen = True, wrap_screen_output = False, *args, **kwargs):
        """Args:
                for_screen (bool): if True (default), this is intended for screen output
                               (easier to read visually). if False, it is for file output
                               (easier to machine-read).
                *args, **kwargs: passed to super().__init__."""
            
        self.for_screen = for_screen
        width = shutil.get_terminal_size((120, 20))[0]
        if for_screen and wrap_screen_output:
            self.wrapper = textwrap.TextWrapper(width = width, subsequent_indent="\t\t\t ")
        else:
            self.wrapper = None
        super().__init__(*args, **kwargs)

    
    def format(self, record):
        """Callback function asking us to format the `record`."""
        E = e = "" # begin/end emphasis
        if self.for_screen:
            self.datefmt = "%m/%d %I:%M:%S"
            I = " " # dividing symbol
            success = record.__dict__.get('_success', False)
            timer = record.__dict__.get('_timer', False)
            important = record.__dict__.get('_important', False)
            logLevel = LogSymbols.getLogSymbol(record.levelno, success = success, timer = timer, important = important)
            if record.__dict__.get('_important', False):
                E = LogSymbols.EMPHASIS  # begin emphasis
                e = LogSymbols.CLEAR     # end emphasis
        else:
            self.datefmt = "%m/%d/%y %I:%M:%S"
            logLevel = "%(levelname).4s"
            I = "|"  # dividing symbol

        if self.for_screen and record.levelno == INFO:
            self._style._fmt = f'%(asctime)s{I}{logLevel}{I}{E}[%(name)s]{I}%(message)s{e}'
        else:
            self._style._fmt = f'%(asctime)s{I}{logLevel}{I}{E}(%(filename)s:%(lineno)d){I}[%(name)s]{I}{I}%(message)s{e}'
        txt = super().format(record)

        if self.wrapper:
            txt = self.wrapper.fill(txt)

        return txt

class BareFormatter(logging.Formatter):
    """Custom formatter that produces minimal messages (without any metadata)"""
    def format(self, record):
        """Callback asking us to format 'record'"""
        self._style._fmt = f'%(message)s'
        return super().format(record)


############## Logger creation and config ####################

def _make_main_logger(name=MAIN_LOGGER_NAME, outdir=DEFAULT_LOGGER_DIR, fileLevel=DEBUG, printLevel=INFO):
    """Creates and configures a new main application-level logger that writes to both screen and file. 
       The logfile's name includes the creation date, so there is a different logfile each day.

       NOTE: users rarely need to call this function explicitly, as it is called when the module is
       imported to create and configure the <this_module>.logger object.
       Params:
            name (str): name of logger. Will be included in logfile name.
            outdir (str): directory where to create log file.
            fileLevel: minimal importance level at which to write to file. DEBUG is lowest, ERROR or CRITICAL is highest.
            printLevel: minimal importance level at which to print the message to screen.
        Returns:
            A configured instance of logging.Logger
    """

    logger = logging.getLogger(name)

    # if logger is already configured, do not configure it again (to avoids duplicate outputs)
    if not len(logger.handlers):
        logger.setLevel(DEBUG)

        screenfmt = MyFormatter(for_screen = True)
        filefmt = MyFormatter(for_screen=False)
        
        if not os.path.exists(outdir):
            os.makedirs(outdir)

        # formatter = logging.Formatter(
        #     '%(asctime)s|%(name)s|%(levelname)3s||%(message)s', '%m/%d/%y %I:%M:%S')

        # Main logfile handler for formatted printing to logfile
        logfile = os.path.join(outdir, time.strftime(f"{name}-log-%Y-%m-%d.log"))
        fh = logging.FileHandler(logfile)
        fh.setLevel(fileLevel)
        fh.setFormatter(filefmt)
        fh.set_name("main_logfile")
        logger.addHandler(fh)

        # Stdout handler for formatted printing to screen
        stdouth = logging.StreamHandler(sys.stdout)
        stdouth.setLevel(printLevel)
        stdouth.setFormatter(screenfmt)
        stdouth.set_name("stdout")
        logger.addHandler(stdouth)

    return logger

"""The root logger"""
_main_logger = MyModuleLogger(_make_main_logger(MAIN_LOGGER_NAME), extra = None)
_main_logger.debug("<<<<<<<<<<<< Logger (re)initialized >>>>>>>>>>>>")

"""Default logger (for legacy apps)"""
logger = make_module_logger("logger")

######### Hook into system exception-handing ########

def _log_except_hook(exc_type, exc_value, exc_traceback):
    """We register this function with sys.excepthook below
    so we log all of our exceptions to the main logfile."""
    text = "".join(traceback.format_exception(
        exc_type, exc_value, exc_traceback))
    #sep = "\n=================\n"
    error_str = f"Unhandled exception: {str(exc_type)}\n=================\n{text}"
    for line in error_str.splitlines():
        _main_logger.critical(line)
    #logger.critical(f"Unhandled exception: {str(exc_type)}{sep}{text}")

#"""Register our hook"""
sys.excepthook = _log_except_hook

