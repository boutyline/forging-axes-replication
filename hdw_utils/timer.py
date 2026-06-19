""" Simple timer to time tasks and output the elapsed time to screen and log file. 

    Usage:
        Option 1, use the TimerFactory to make module-level timers (preferred):
        ```
        from hdw_utils.timer import TimerFactory 
        Timer = TimerFactory(log = mylogger)
        BriefTimer = TimerFactory(log = mylogger, brief = True)

        with Timer("timing something"):  # simple usage
            pass # do something
        with BriefTimer("timing something brief"):
            pass # do something

        with Timer("time something else) as t2: # advanced usage
            t2.log("something something")
            t2.log_elapsed("Time since we started")
        
        duration = t2.stopped - t2.started
        ```

        Option 2, use Timer and BriefTimer directly (simpler, but log file output will be missing module name)
        ```
        from hdw_utils.timer import Timer, BriefTimer
        # the rest of the usage is same as above
        ```

    (Created by Andrei Boutyline in 2018.)
    """

import time
import datetime
from hdw_utils.logger import make_module_logger, INFO
logger = make_module_logger("timer")

def rounddelta(seconds, precision=3, roundabove = 1.):
    """Helper method:
       Convert seconds to h:mm:ss.microseconds format, with microseconds 
       rounded to `precision` digits.
       Args: 
            seconds (float): time in seconds
            precision (int, optional): how many digits to round microsecond to.
                if `precision == 0`, microseconds are dropped entirely.
            roundabove (float): only round microseconds if `seconds` > `roundabove`.
       Returns: `str`"""

    td = datetime.timedelta(seconds=seconds)
    parts = str(td).split(".")
    if precision == 0:
        return parts[0]  # drop microseconds
    else:
        if 0. < seconds < roundabove:
            pass
        else:
            parts[1] = parts[1][:precision]  # round the microseconds to precision
    return ".".join(parts)

class Timer:
    """Times a task and outputs the elapsed time to screen and log file.
       Usage examples:
        : with Timer("mytask"):
        :     <do my task>
       
       Advanced usage:
        : with Timer("mytask", log = mylogger) as ti:
        :     <start my task>
        :     ti.elapsed ("Partly done at") # output time elapsed
        :     <end my task>
        : # The execution time of "mytask" is still available in ti.stopped - ti.started

    """
    def __init__(self, name = None, log = logger, loglevel = INFO, precision = 3):
        """Creates a new Timer.
        Args:
            name (str, optional): name of this timer. Used in output.
            log (logging.logger): logger object to receive output. default is hdw_utils.logger.
            loglevel (logging.<loglevel>, optional): the logging importance level at which timer messages are written to log.
        """
        self.loglevel = loglevel
        self.logger = log
        self.precision = precision
        self.started = None
        self.stopped = None
        
        if name is None:
            self.name = str(id(self))
        else:
            self.name = name

    def log_elapsed(self, msg):
        """Log `msg` to logger, followed by current time elapsed since start"""
        interval = time.time() - self.started
        msg += f" (elapsed: {rounddelta(interval, self.precision)})"
        self.log(msg)

    def fmt_total_time(self):
        """Returns a formatted string describing the total time it took for timer to complete."""
        return rounddelta(self.stopped - self.started, self.precision)

    def log(self, msg, detailed = True):
        """Manually write a message to this Timer's logger.
        Args:
            msg (str): message to write
            detailed (bool): whether to include (True, default) or exclude the timer name in the output 
        """
        if detailed:
            msg = f"Timer \"{self.name}\" {msg}"
            
        self.logger.timer(msg)

    @staticmethod
    def now():
        """Returns a formatted string for current date and time (convenience function)."""
        return datetime.datetime.now().strftime("%m/%d/%Y, %H:%M:%S")

    def __enter__(self):
        """Called automatically when the `with Timer()` block starts. 
           Logs starting time to self.logger."""
        self.started = time.time()
        self.log("started.")
        return self
        
    def __exit__(self, type, *args):
        """Called automatically when the `with` block is finished.
           Logs stopping message to self.logger"""
        self.stopped = time.time()
        if type is None:  # normal completion; no exception ocurred
            statusmsg = "completed:"
        else:
            statusmsg = "halted due to error:"
        msg = f"{statusmsg} {self.fmt_total_time()}"
        self.log(msg)


class BriefTimer(Timer):
    """Same as Timer but only logs/prints time on completion."""
    
    def __enter__(self):
        """Called automatically when the `with Timer()` block starts.
           Does not write to logger."""
        self.started = time.time()
        return self

    def __exit__(self, type, *args):
        """Called automatically when the `with` block is finished.
           Logs stopping message to self.logger"""
        self.stopped = time.time()
        interval = self.stopped - self.started
        if type is None: # normal completion; no exception ocurred
            msg = f"{self.name} took {rounddelta(interval, self.precision)}."
            self.logger.success(msg)
        else:
            msg = f"{self.name} failed after {rounddelta(interval, self.precision)}."
            self.logger.timer(msg)


class TimerFactory:
    """Timer factory that allows some timer creation parameter to be pre-specified.
       Usage:
            from hdw_utils.timer import TimerFactory 
            Timer = TimerFactory(log = mylogger)
            BriefTimer = TimerFactory(log = mylogger, brief = True)

            with Timer("timing something"): ## this creates a Timer with log == mylogger
                pass # do something
            with BriefTimer("timing something brief") ## this creates a BriefTimer with log == mylogger
                pass # do something
        """

    def __init__(self, brief = False, **kwargs):
        """
        Args:
            brief (bool, default: False): if True, __call__ will return a BriefTimer; else, a Timer.
                (Note that __call__(brief = X) will override this with X)
            **kwargs: args passed to Timer or BriefTimer
        """
        self.defaultargs = kwargs
        self.defaultargs["brief"] = brief

    def __call__(self, *args, **kwargs):
        """Create a Timer or BriefTimer with presupplied parameters. 
           Args:
                *args, **kwargs: passed to timer object. These kwargs override initial ones from __init__."""
        myargs = self.defaultargs.copy()
        myargs.update(kwargs)
        brief = myargs.pop("brief", False)

        if brief:
            return BriefTimer(*args, **myargs)
        else:
            return Timer(*args, **myargs)

    @staticmethod
    def now():
        """Returns a formatted string for current date and time (convenience function)."""
        return datetime.datetime.now().strftime("%m/%d/%Y, %H:%M:%S")

if __name__ == "__main__":
    acc = 0
    with Timer("Testing") as t:
        for i in range(0, 100000000):
            acc += i
            if i == 10000000:
                t.log_elapsed("10% of the way there")
    print(f"... and that total time again is...: {t.fmt_total_time()}")

