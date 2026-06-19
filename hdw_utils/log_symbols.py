# -*- coding: utf-8 -*-
"""Provide log symbols for various log levels.

    AGB: Adapted with small changes from https://github.com/manrajgrover/py-log-symbols
    Created on 8/23/22.
"""
#import platform
import sys
from colorama import init, deinit, Fore, Back, Style
import logging

init(autoreset=True)

_MAIN = {
    'info': 'ℹ',
    'debug': '⍰',
    'success': '✔',
    'warning': '⚠',
    'error': '✖',
    'timer': '⧗',
    'start': '🚗',
    'none': '.'
}

_FALLBACKS = {
    'info': 'i',
    'debug' : '?', 
    'success': 'Y',
    'warning': '!',
    'error': 'X',
    'timer' : 't',
    'start' : '>',
    'none' : '.'
}

def is_supported():
    """Check whether or not stdout supports unicode symbols.
    (AGB: Added this version on 8/23/22)

    Returns (bool): True if stdout supports unicode, False otherwise.
    """
    if sys.stdout.encoding.lower().startswith('utf'):  # and platform.system() != 'Windows'
        return True
    else:
        return False

_SYMBOLS = _MAIN if is_supported() else _FALLBACKS


class LogSymbols: # pylint: disable=too-few-public-methods
    """Collection of logging symbols.
    Attributes
    ----------
    NONE : str
        No symbol (blank)
    ERROR : str
        Colored error symbol
    INFO : str
        Colored info symbol
    DEBUG : str
        Colored debug symbol
    SUCCESS : str
        Colored success symbol
    WARNING : str
        Colored warning symbol
    """

    NONE = Fore.WHITE + _SYMBOLS['none'] + Fore.RESET
    INFO = Fore.CYAN + _SYMBOLS['info'] + Fore.RESET
    DEBUG = Fore.WHITE + _SYMBOLS['debug'] + Fore.RESET  # + Style.DIM
    SUCCESS = Fore.GREEN + _SYMBOLS['success'] + Fore.RESET
    TIMER = Fore.BLUE + _SYMBOLS['timer'] + Fore.RESET
    START = _SYMBOLS['start']
    WARNING = Fore.YELLOW + _SYMBOLS['warning'] + Fore.RESET
    ERROR = Fore.RED + _SYMBOLS['error'] + Fore.RESET
    IMPORTANT = Back.YELLOW + Fore.RED + _SYMBOLS['info'] + Fore.RESET + Back.RESET
    EMPHASIS = Style.BRIGHT + Fore.YELLOW
    CLEAR = Style.RESET_ALL


    @classmethod
    def getLogSymbol(Cls, loglevel = None, success = False, timer = False, important = False):
        """Get log symbol for success, or for a logging.<loglevel>.
        Args:
            loglevel (logging.<loglevel> or None): one of logging.INFO, logging.DEBUG, logging.WARNING (or logging.WARN),
                        and logging.ERROR (or logging.CRITICAL or logging.FATAL).
            success (bool): should we get symbol for success instead? If True, this overrides loglevel, important, or timer.
            important (bool): should we get symbol for timer instead? If True, this overrides loglevel or timer
            timer (bool): should we get symbol for timer instead? If True, this overrides loglevel.
        """

        if success:
            return Cls.SUCCESS
        elif timer:
            return Cls.TIMER
        elif important:
            return Cls.IMPORTANT
        elif loglevel == logging.INFO:
            return Cls.INFO
        elif loglevel == logging.DEBUG:
            return Cls.DEBUG
        elif loglevel in (logging.WARNING, logging.WARN):
            return Cls.WARNING
        elif loglevel in (logging.ERROR, logging.CRITICAL, logging.FATAL):
            return Cls.ERROR
        else:
            return Cls.NONE


deinit()


