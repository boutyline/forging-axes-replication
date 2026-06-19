"""This is a QUICK AND DIRTY PATCH to statsmodels.iolib.summary2 that fixes some annoying problems with summary_col.
It changes p < 0.10 from * to # and updates the other p-values accordingly, adds the ability to adjust parentheses
characters for compatibility with Excel, and adds the ability to suppress footer below model output.
It also adds two new functions:
    * summary_col_nofixed is a version of summary_col that does not print fixed effects predictors
    * parial_rsq is a function that calculates the partial rsquared of a list of models[1:] that are nested in model[0]

It is not 100% guaranteed to work. Use at your own risk.

Created by Andrei on 6/21/23"""

import statsmodels
import warnings
from functools import reduce
import pandas as pd
import numpy as np

SUPPORTED_VERSIONS = ['0.13.5'] # versions of statsmodels where this was tested to work
UNSUPPORTED_VERSIONS = []       # versions where this was tested and found NOT to work

if statsmodels.__version__ in UNSUPPORTED_VERSIONS:
    raise NotImplementedError(f"hdw_utils.ols_summary2_monkeypatch: statsmodels {statsmodels.__version__} is an unsupported version. Cannot use monkey patch.")

if statsmodels.__version__ not in SUPPORTED_VERSIONS and statsmodels.__version__ not in UNSUPPORTED_VERSIONS:
    warnings.warn(f"""hdw_utils.ols_summary2_monkeypatch: statsmodels {statsmodels.__version__} is an UNTESTED version of
 statsmodels. The monkey patch may or may not work. After testing, add this version number to
 hdw_utils.ols_summary2_monkeypatch.SUPPORTED_VERSIONS or .UNSUPPORTED_VERSIONS, as appropriate.""")

from statsmodels.iolib.summary2 import _make_unique, _col_info, summary_params, Summary
from statsmodels.regression.linear_model import RegressionResults

def _col_params(result, float_format='%.4f', stars=True, parentheses="()"):
    """Stack coefficients and standard errors in single column
    AGB: modifying version from statsmodels.iolib.summary2 to do the following:
        - change p < 0.10 from * to #, p < .05 from ** to *, etc.
        - add p < 0.01 = "***"
        - add parameter parentheses to control the parentheses characters. This adds a workaround for excel because it 
            interprets "(1)" as -1.
        - 
    """

    # Extract parameters
    res = summary_params(result)
    # Format float
    for col in res.columns[:2]:
        res[col] = res[col].apply(lambda x: float_format % x)
    # Std.Errors in parentheses
    res.iloc[:, 1] = parentheses[0] + res.iloc[:, 1] + parentheses[1]

    # Significance stars
    if stars:
        idx = (res.iloc[:, 3] < .1) & (res.iloc[:, 3] >= .05) # indexes rows where the 0.05 < third col < .1 
        res.loc[idx, res.columns[0]] = res.loc[idx, res.columns[0]] + '#' 
        idx = res.iloc[:, 3] < .05
        res.loc[idx, res.columns[0]] = res.loc[idx, res.columns[0]] + '*'
        idx = res.iloc[:, 3] < .01
        res.loc[idx, res.columns[0]] = res.loc[idx, res.columns[0]] + '*'
        idx = res.iloc[:, 3] < .001
        res.loc[idx, res.columns[0]] = res.loc[idx, res.columns[0]] + '*'
        
    # Stack Coefs and Std.Errors
    res = res.iloc[:, :2]
    res = res.stack()

    rsquared = getattr(result, 'rsquared', np.nan)
    rsquared_adj = getattr(result, 'rsquared_adj', np.nan)
    r2 = pd.Series({('R-squared', ""): rsquared,
                    ('R-squared Adj.', ""): rsquared_adj})

    if r2.notnull().any():
        r2 = r2.apply(lambda x: float_format % x)
        res = pd.concat([res, r2], axis=0)
    res = pd.DataFrame(res)
    res.columns = [str(result.model.endog_names)]
    return res

def summary_col(results, float_format='%.3f', model_names=(), stars=False,
                info_dict=None, regressor_order=(), drop_omitted=False,
                parentheses = "()", title = None, print_footer = True):
    """
    Summarize multiple results instances side-by-side (coefs and SEs). 
    This version lightly modified by AGB to adjust *'s for p-values.

    Parameters
    ----------
    results : statsmodels results instance or list of result instances
    float_format : str, optional
        float format for coefficients and standard errors
        Default : '%.3f' (HDW default)
    model_names : list[str], optional
        Must have same length as the number of results. If the names are not
        unique, a roman number will be appended to all model names
    stars : bool
        print significance stars
    info_dict : dict, default None
        dict of functions to be applied to results instances to retrieve
        model info. To use specific information for different models, add a
        (nested) info_dict with model name as the key.
        Example: `info_dict = {"N":lambda x:(x.nobs), "R2": ..., "OLS":{
        "R2":...}}` would only show `R2` for OLS regression models, but
        additionally `N` for all other results.
        Default : None (use the info_dict specified in
        result.default_model_infos, if this property exists)
    regressor_order : list[str], optional
        list of names of the regressors in the desired order. All regressors
        not specified will be appended to the end of the list.
    drop_omitted : bool, optional
        Includes regressors that are not specified in regressor_order. If
        False, regressors not specified will be appended to end of the list.
        If True, only regressors in regressor_order will be included.
    parentheses : str, optional:
        which parentheses characters to use for standard errors. Default: "()"
    title : str, optional (HDW parameter)
        If not None, this title is placed at the top above the rest of the output.
    print_footer : bool, optional (HDW parameter)
        print a footer describing standard errors and significance stars
    """

    if not isinstance(results, list):
        results = [results]

    cols = [_col_params(x, stars=stars, float_format=float_format, parentheses = parentheses) for x in
            results]

    # Unique column names (pandas has problems merging otherwise)
    if model_names:
        colnames = _make_unique(model_names)
    else:
        colnames = _make_unique([x.columns[0] for x in cols])
    for i in range(len(cols)):
        cols[i].columns = [colnames[i]]

    def merg(x, y):
        return x.merge(y, how='outer', right_index=True,
                       left_index=True)

    summ = reduce(merg, cols)

    if regressor_order:
        varnames = summ.index.get_level_values(0).tolist()
        vc = pd.Series(varnames).value_counts()
        varnames = vc.loc[vc == 2].index.tolist()
        ordered = [x for x in regressor_order if x in varnames]
        unordered = [x for x in varnames if x not in regressor_order]
        new_order = ordered + unordered
        other = [x for x in summ.index.get_level_values(0)
                 if x not in new_order]
        new_order += other
        if drop_omitted:
            for uo in unordered:
                new_order.remove(uo)
        summ = summ.loc[new_order]

    idx = []
    index = summ.index.get_level_values(0)
    for i in range(0, index.shape[0], 2):
        idx.append(index[i])
        if (i + 1) < index.shape[0] and (index[i] == index[i + 1]):
            idx.append("")
        else:
            idx.append(index[i + 1])
    summ.index = idx

    # add infos about the models.
    if info_dict:
        cols = [_col_info(x, info_dict.get(x.model.__class__.__name__,
                                           info_dict)) for x in results]
    else:
        cols = [_col_info(x, getattr(x, "default_model_infos", None)) for x in
                results]
    # use unique column names, otherwise the merge will not succeed
    for df, name in zip(cols, _make_unique([df.columns[0] for df in cols])):
        df.columns = [name]

    def merg(x, y):
        return x.merge(y, how='outer', right_index=True,
                       left_index=True)

    info = reduce(merg, cols)
    dat = pd.DataFrame(np.vstack([summ, info]))  # pd.concat better, but error
    dat.columns = summ.columns
    dat.index = pd.Index(summ.index.tolist() + info.index.tolist())
    summ = dat

    summ = summ.fillna('')

    smry = Summary()
    smry._merge_latex = True

    smry.add_df(summ, header=True, align='l')

    if print_footer:
        smry.add_text(f'Standard errors in {parentheses[0]}parentheses{parentheses[1]}.')
        if stars:
            smry.add_text('# p<.1, * p<.05, **p<.01, ***p<.001')

    if title is not None:
        smry.add_title(title)

    return smry

def summary_col_nofixed(models : "RegressionResults|list[RegressionResults]|dict[str,RegressionResults]",  
                        omit_regex : str = ".*\[.*\]", include_params : list[str] = [], stars = True, 
                        show_dv = False, show_partial_rsq : bool = None, show_bic_delta = True, **kwargs):
    """Wraps `statsmodels.iolib.summary2.summary_col`, which provides journal-table-like output for regression models.
       This function adds the ability to easily hide fixed effects (or other parameters) from regression summaries.
       WARNING: by default, this omits all categorical predictors, since they cannot be distinguished from fixed effects.
        To be more discerning, change the omit_regex parameter by prefixing the specific name of the variable to omit.
    Args:
        models (statsmodels results instance, list of ~~~, or dict of ~~~): Models to summarize. If dict,
            the keys are interpreted as model names and passed to summary_col.
        omit_regex (str, optional): Regular expression for parameters to omit. Default (".*\[.*\]".) matches parameters
            with [] in their names, which should generally match fixed effects.
        include_params (list, optional): Any params in this list will always be included in output, even if they 
            match the regex for fixed effects. They will be included in specified order. Defaults to [].
        show_dv (bool, optional): should the dependent variable be reported as well? Defaults to False.
        show_partial_rsq (bool, optional): should we calculate the partial Rsquared (net of first model in list)? If None (default),
            this is set to on if the first model contains fixed effects, and otherwise off.
        show_bic_delta (bool, optional): should we calculate the BIC delta (net of first model in list)? Default: True.
        **kwargs: passed to HDW version of summary_col call. Note that regressor_order cannot be specified (use include_params instead).
    Returns:
        Results from summary_call, with the specified parameters omitted.
    """
    model_names = kwargs.pop("model_names", ())

    if isinstance(models, dict):
         model_names = list(models.keys())
         models = list(models.values())

    if not isinstance(models, list):
        models = [models]

    include_names = include_params.copy()
    fe_present = 0
    for model in models:
        curix = model.params.index
        toadd = list(curix[~curix.str.match(omit_regex)]) # parameters to add to omit list
        toadd = [name for name in toadd if name not in include_names]
        include_names += toadd
        fe_present = fe_present + curix.str.match(omit_regex).any()

    extra_summary = {}
    if show_partial_rsq is None: # auto-detect show_partial_rsq: are there FEs in first model?
        show_partial_rsq = models[0].params.index.str.match(omit_regex).any()
    if show_partial_rsq:
        extra_summary["R-squared Part."] = lambda mod: partial_rsq(mod, models[0])
    extra_summary["BIC"] = lambda mod: str(round(mod.bic))
    if show_bic_delta:
        extra_summary["BIC delta"] = lambda mod: str(round(mod.bic - models[0].bic))

    if fe_present > 0:
        extra_summary["Fixed effects?"] = lambda mod: str(int(mod.params.index.str.match(omit_regex).sum()))
    extra_summary["N"] = lambda mod: str(int(mod.nobs))

    if show_dv:
        extra_summary["Dependent var."] = lambda mod: mod.model.endog_names

    return summary_col(models, regressor_order = include_names, drop_omitted = True, info_dict = extra_summary,
                       model_names = model_names, stars = stars, 
                       **kwargs)




def partial_rsq(model1 : RegressionResults, model0 : RegressionResults):
    """The Rsq improvement in model1 over model0. model1 must be nested within model0."""
    try:
        ratio = (1 - model1.rsquared)/(1 - model0.rsquared)
        res = 1 - ratio
    except ZeroDivisionError:
        res = 0
    if res == 0:
        res = ""
    return res



def slogit(p, epsilon=1e-6):
    """
    A safe version of logit (log(p/(1-p))) that never return +- Inf. 
    It accomplishes this by clipping the input probabilities to [epsilon, 1-epsilon]

    
    Parameters:
    -----------
    p : array-like
        Probability values to transform (should be between 0 and 1)
    epsilon : float, optional
        Small constant to add/subtract from probabilities of 0/1 to prevent undefined log values
        
    Returns:
    --------
    array-like
        Logit-transformed values
    """
    # Convert input to numpy array
    p = np.array(p)
    
    # Input validation
    if np.any((p < 0) | (p > 1)):
        raise ValueError("All values must be between 0 and 1")
    
    # Add small constant to 0s and subtract from 1s
    p = np.clip(p, epsilon, 1 - epsilon)
    
    # Perform logit transformation
    return np.log(p / (1 - p))
