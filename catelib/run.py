"""One optional experiment runner and CLI; estimators remain usable directly.

Register a method constructor, dataset provider or metric function in the explicit
catalogues below. CLI extensions can do the same in an importable Python module.
"""
import argparse
from catelib.progress import progress
import sys
if __name__ == "__main__":
    sys.modules["catelib.run"] = sys.modules[__name__]
from functools import partial
import importlib
import json
from pathlib import Path
import time
import numpy as np
from sklearn.base import clone

from catelib.methods.static.neural.h_learner import HLearner
from catelib.methods.static.neural.adversarial import DRCFRPlus, SNetPlus
from catelib.methods.static.neural.hyperite import (
    HyperDRLearnerPartial, HyperMitNet, HyperRALearner, HyperSLearner,
    HyperSNet, HyperTARNet, HyperTLearner,
)
from catelib.methods.static.neural.s_learner import SLearner
from catelib.methods.static.meta.sklearn_s_learner import SklearnSLearner
from catelib.methods.static.meta.independent_outcomes import IndependentOutcomes
from catelib.methods.static.meta.t_learner import TLearner
from catelib.methods.static.structured.compositional_regression import CompositionalRegression
from catelib.methods.static.neural.deconfounder import Deconfounder
from catelib.methods.static.neural.vsr import VSR
from catelib.methods.static.neural.scp import SCP
from catelib.methods.static.neural.cisi_net import CISINet
from catelib.methods.static.neural.cihsi_net import CIHSINet
from catelib.methods.static.neural.ncore import NCoRE
from catelib.methods.static.neural.tece_vae import TECEVAE
from catelib.methods.static.meta.dr_learner import DRLearner
from catelib.methods.static.neural.tarnet import TARNet
from catelib.methods.static._inputs import validate_treatment
from catelib.methods.static.meta.x_learner import XLearner
from catelib.methods.static.meta.r_learner import RLearner
from catelib.methods.static.trees.causal_forest import CausalForest
from catelib.methods.static.trees.causal_forest_dml import CausalForestDML
from catelib.methods.static.foundation.causal_pfn import CausalPFN
from catelib.methods.static.neural.dc_net import DCNet
from catelib.datasets import composite, diabetes
from catelib.data import Dataset, split_data
from catelib.metrics.effects import evaluate, evaluate_interactions, evaluate_policy
from catelib.tuning import tune as tune_estimator
from catelib.results import experiment_folder, save_evaluation, completed_model

METHODS = {
    'drcfr-plus': DRCFRPlus, 'snet-plus': SNetPlus,
    'hyper-s': HyperSLearner, 'hyper-t': HyperTLearner, 'hyper-tarnet': HyperTARNet,
    'hyper-mitnet': HyperMitNet, 'hyper-snet': HyperSNet,
    'hyper-ra': HyperRALearner, 'hyper-dr': HyperDRLearnerPartial,
    'x-learner': XLearner, 'r-learner': RLearner, 'causal-forest': CausalForest,
    'causal-forest-dml': CausalForestDML, 'causal-pfn': CausalPFN, 'dc-net': DCNet,
    's': SLearner, 'sklearn-s': SklearnSLearner, 'ridge': CompositionalRegression,
    'xs': partial(IndependentOutcomes, estimator=SLearner()),
    't': partial(TLearner, estimator=SLearner()),
    'dec': partial(Deconfounder, estimator=SLearner()),
    'vsr': partial(VSR, estimator=SLearner()),
    'scp': partial(SCP, estimator=SLearner(), first_stage='dr-cfr'),
    'scp-s': partial(SCP, estimator=SLearner(), first_stage='s'),
    'cisi': CISINet, 'cihsi': CIHSINet, 'ncore': NCoRE,
    'tece': TECEVAE, 'tece-marginal': partial(TECEVAE, inference='marginal'),
    'dr': DRLearner, 'tarnet': partial(TARNet, balancing=0.0),
    'cfr': partial(TARNet, balancing=0.1),
}
METHODS.update(h=HLearner, xh=partial(IndependentOutcomes, estimator=HLearner()))

DATASETS = {'composite': composite, 'diabetes': diabetes}


def effects(model, data, X, interventions, reference, options):
    return evaluate(model, data.truth, X, interventions, reference,
                    holdout_pattern=options.get('holdout_pattern'),
                    allow_unsupported=isinstance(model,(TLearner,DRLearner,TARNet)))


def interactions(model, data, X, interventions, reference, options):
    return evaluate_interactions(model, data.truth, X, reference, np.max(interventions,axis=0))


def policy(model, data, X, interventions, reference, options):
    return evaluate_policy(model, data.truth, X, interventions,
                           options.get('utility_weights', np.ones(data.Y.shape[1])),
                           options.get('treatment_costs'))

# Metric callable signature is shared; truth requirements are explicit.
METRICS = {'effects': effects, 'interactions': interactions, 'policy': policy}
TRUTH_REQUIRED = {'effects','interactions','policy'}


def make_estimator(method, *, outcome_types, parameters=None, training=None, seed=0):
    """Resolve explicit parameters, including nested sklearn estimator__ parameters."""
    model = clone(METHODS[method]())
    available = model.get_params(deep=True)
    values = {}
    for key in available:
        if key.split('__')[-1] == 'outcome_types':
            values[key] = tuple(outcome_types)
        elif key.split('__')[-1] == 'random_state':
            values[key] = seed
    for name,value in (training or {}).items():
        targets = [key for key in available if key.split('__')[-1] == name]
        if not targets:
            raise ValueError(f'{method} does not support training parameter {name}; use method-specific config.')
        for key in targets:
            values[key] = value
    overlap = set(parameters or {}) & {key for key in values if key.split('__')[-1] in (training or {})}
    if overlap:
        raise ValueError(f'Duplicate model/training parameters: {sorted(overlap)}')
    values.update(parameters or {})
    return model.set_params(**values)


def run(*, method, dataset='composite', dataset_params=None, split=None,
        parameters=None, training=None, tuning=None, seeds=(0,), metrics=('effects',),
        output='results/default', scenario='default', evaluation=None, data_seed=0, causal=None):
    """Tune once, then evaluate fresh fits across seeds on the same patient splits.

    dataset may be a registered name or a Dataset holding observational arrays.
    For a DataFrame, pass causal with resolve_inputs options and lists of
    treatment_types and outcome_types. The harness uses a single feature matrix.
    No metric requiring counterfactual truth is valid without a truth provider.
    All fits use training patients; validation selects hyperparameters/stopping.
    Returns verified evaluation directories, not an in-memory fitted estimator.
    """
    import torch
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Supply at least one unique evaluation seed.')
    torch.set_num_threads(1)
    evaluation = dict(evaluation or {})
    data = DATASETS[dataset](data_seed=data_seed, **(dataset_params or {})) if isinstance(dataset,str) else dataset
    named = None
    if causal is not None:
        from catelib.identification import resolve_inputs
        options = dict(causal)
        treatment_types = tuple(options.pop("treatment_types"))
        outcome_types = tuple(options.pop("outcome_types"))
        template = make_estimator(method, outcome_types=outcome_types,
                                  parameters=parameters, training=training)
        named = resolve_inputs(template, data=data, **options)
        if any(value is not None for value in (named.W, named.Z, named.M)):
            raise ValueError("The experiment harness currently accepts only X, Y and T.")
        if len(outcome_types) != named.Y.shape[1]:
            raise ValueError("Supply one type per outcome.")
        data = Dataset(named.X, named.Y, named.T, treatment_types, outcome_types)
        evaluation["identification"] = named.identification.metadata()
    if not isinstance(data,Dataset):
        raise TypeError('Dataset providers must return Dataset.')
    unknown = set(metrics)-METRICS.keys()
    if unknown:
        raise ValueError(f'Unknown metrics: {unknown}')
    if data.truth is None and set(metrics)&TRUTH_REQUIRED:
        raise ValueError('Requested metrics require simulation truth; register an observational metric or use metrics=[].')
    splits = split_data(data, **dict({'seed':data_seed+2}, **(split or {})))
    train, validation, test = (data.subset(splits[k]) for k in ('train','validation','test'))
    missing = evaluation.get('missing_outcome_rate', 0)
    if not 0 <= missing < 1:
        raise ValueError('missing_outcome_rate must lie in [0,1).')
    if missing:
        X,Y,T = train
        mask=np.random.default_rng(data_seed+4).random(Y.shape)<missing
        train=(X,np.where(mask,np.nan,Y),T)
    base = make_estimator(method, outcome_types=data.outcome_types, parameters=parameters, training=training,
                          seed=(tuning or {}).get('model_seed',0))
    validate_treatment(base, data.treatment, kinds=data.treatment_types)
    folder=experiment_folder(output,method=method,dataset=dataset,data_seed=data_seed,
                             train=train,validation=validation,test=test,estimator=base,
                             tuning=tuning,evaluation=evaluation,metrics=metrics,scenario=scenario)
    np.savez_compressed(folder/'data.npz',X=data.X,Y=data.Y,treatment=data.treatment,**splits)
    print(f'{scenario}/{method}: {len(train[0])} training, {len(validation[0])} validation, {len(test[0])} test patients',flush=True)
    best_params={}
    if tuning is not None:
        search_options={k:v for k,v in tuning.items() if k!='model_seed'}
        search=tune_estimator(base,train=train,validation=validation,save_dir=folder/'tuning',**search_options)
        best_params=search.best_params
        # Evaluation seeds represent initialization, not a tunable model choice.
        if any(k.split('__')[-1]=='random_state' for k in best_params):
            raise ValueError('Do not tune random_state; configure model_seed and evaluation seeds separately.')
    reference=np.asarray(evaluation.get('reference',[0 if t=='binary' else .5 for t in data.treatment_types]))
    interventions=np.asarray(evaluation['interventions']) if 'interventions' in evaluation else (
        data.truth.intervention_grid(evaluation.get('doses',[.25,.75])) if data.truth else np.array([reference]))
    outputs=[]
    for i,seed in enumerate(seeds):
        destination=folder/f'seed-{seed}'
        status=completed_model(destination,'evaluation')
        progress('evaluation', i, len(seeds), f'seed={seed} running')
        if status is not None:
            progress('evaluation', i+1, len(seeds), f'seed={seed} cached')
            outputs.append(destination)
            continue
        model=clone(base).set_params(**best_params)
        model.set_params(**{k:seed for k in model.get_params(deep=True) if k.split('__')[-1]=='random_state'})
        start=time.perf_counter()
        model.fit(*train[:2],treatment=train[2],validation_data=validation)
        if named is not None:
            model.identification_ = named.identification
            model.input_schema_ = named.schema
        elapsed=time.perf_counter()-start
        payload={}
        for name in metrics:
            try:
                payload[name]=METRICS[name](model,data,test[0],interventions,reference,evaluation)
            except ValueError as error:
                if method not in ('t','dr','tarnet','cfr'): raise
                payload[name]=dict(status='unsupported',reason=str(error))
        save_evaluation(destination,model=model,data=data,splits=splits,
                        interventions=interventions,reference=reference,metrics=payload,
                        method=method,scenario=scenario,seed=seed,fit_seconds=elapsed,best_params=best_params)
        progress('evaluation', i+1, len(seeds), f'seed={seed} {elapsed:.2f}s')
        outputs.append(destination)
    return outputs



def holistic_jobs(config, *, profile='paper', dataset='synthetic', model='A'):
    """Settings from the holistic paper supplement; each seed is a new DGP draw.

    Causal AI for Personalised Treatments Needs a Holistic Approach,
    https://openreview.net/forum?id=KPrzYB2IEj, Appendix B.
    """
    settings = config['profiles'][profile]
    experiments = [('interaction', settings['s_grid'], 10000 if dataset == 'synthetic' else 1000),
                   ('overlap' if dataset == 'synthetic' else 'mismatch',
                    settings['gamma_grid'] if dataset == 'synthetic' else settings['s_grid'],
                    20000 if dataset == 'synthetic' else 5000)]
    if dataset != 'synthetic':
        experiments.append(('support', [1.], 0))
    for experiment, grid, start in experiments:
        for i, value in enumerate(grid):
            for repetition in range(settings['repeats']):
                yield dict(dataset=dataset, model=model, experiment=experiment,
                    s=1. if experiment == 'overlap' else value,
                    gamma=value if experiment == 'overlap' else 2.,
                    seed=start+(1000 if dataset == 'synthetic' else 100)*i+repetition,
                    n=settings['n'], mc_samples=settings.get('mc_samples', 50),
                    model_parameters=config.get('model_parameters', {}).get(model, {}))


def holistic_data(job, config, config_dir):
    """Resolve paper dataset configuration; no estimator fitting."""
    from catelib.datasets.holistic import holistic_synthetic, holistic_semisynthetic
    common = dict(data_seed=job['seed'], s=job['s'])
    if job['dataset'] == 'synthetic':
        return holistic_synthetic(n=job['n'], gamma=job['gamma'], **common)
    paths = {key: str((Path(config_dir)/value).resolve())
             for key, value in config['data'][job['dataset']].items()}
    return holistic_semisynthetic(dataset=job['dataset'], **paths, **common)


def run_holistic(config, config_path, *, profile='paper', dataset='synthetic',
                 model='A', output=None, report_only=False):
    """Fixed-settings paper protocol using CATELib estimators and utilities.

    This protocol intentionally has no tuning/validation: the supplied paper
    uses sklearn defaults and a 60/40 split. Other studies can tune the same
    SklearnSLearner through catelib.tuning without this experiment harness.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import GradientBoostingRegressor
    from catelib.methods.static.meta.sklearn_s_learner import SklearnSLearner
    from catelib.methods.static.structured.holistic_features import HolisticFeatures
    from catelib.policies import BackgroundInterventionModel
    from catelib.metrics.holistic import evaluate_holistic
    from catelib.results import policy_result_folder, save_policy_result, write_json
    from catelib.plotting import report_holistic_results
    root = Path(output) if output else (config_path.parent/config['output']).resolve()
    root = root/profile
    if report_only:
        selection = root/f'{dataset}_{model}_selection.json'
        folders = [Path(p) for p in json.loads(selection.read_text())]
        report_holistic_results(folders, root/'plots'/f'{dataset}_{model}')
        return folders
    folders = []
    jobs = list(holistic_jobs(config, profile=profile, dataset=dataset, model=model))
    for index, job in enumerate(jobs):
        data = holistic_data(job, config, config_path.parent)
        train, test = train_test_split(np.arange(len(data.X)), test_size=.4, random_state=job['seed'])
        regressor = (LinearRegression(**job['model_parameters']) if model == 'A' else
                     GradientBoostingRegressor(**dict({'random_state': job['seed']}, **job['model_parameters'])))
        features = HolisticFeatures(data.X.shape[1], data.truth.beta_g) if model == 'A' else None
        full = SklearnSLearner(regressor=regressor, feature_transformer=features)
        focal = SklearnSLearner(regressor=regressor)
        folder = policy_result_folder(root/'cache', data=data, train=train, test=test,
                                      settings=job, models=[full, focal])
        if completed_model(folder, 'policy') is None:
            if report_only:
                raise ValueError(f'Run missing experiment first: {job}')
            start = time.perf_counter()
            full.fit(data.X[train], data.Y[train], treatment=data.treatment[train])
            focal.fit(data.X[train], data.Y[train], treatment=data.treatment[train, :1])
            background = None if dataset == 'synthetic' else BackgroundInterventionModel().fit(data.X[train], data.treatment[train])
            fit_seconds = time.perf_counter()-start
            arrays = evaluate_holistic(full, focal, data, train, test, background=background,
                mc_samples=job['mc_samples'], fixed_context=0 if dataset == 'synthetic' else 'observed')
            save_policy_result(folder, settings=job, arrays=arrays, train=train, fit_seconds=fit_seconds)
        folders.append(folder)
        progress(f'{dataset}/{model}', index+1, len(jobs), 'completed or cached')
    write_json(root/f'{dataset}_{model}_selection.json', [str(p) for p in folders])
    report_holistic_results(folders, root/'plots'/f'{dataset}_{model}')
    return folders


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--profile', default='paper', help='Paper workflow configuration profile')
    parser.add_argument('--method', help='Estimator name; optional for --report-only')
    parser.add_argument('--report-only', action='store_true', help='Export final tables and plots from saved results, without fitting')
    parser.add_argument('--dataset')
    parser.add_argument('--scenario',default='default')
    parser.add_argument('--n',type=int)
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--tune',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--set',action='append',default=[],metavar='SECTION.KEY=JSON',help='Override any configuration leaf with a JSON value')
    parser.add_argument('--extension',action='append',default=[],help='Import module registering custom components')
    args=parser.parse_args()
    for module in args.extension:
        importlib.import_module(module)
    config=json.loads(args.config.read_text()) if args.config else {}
    if config.get('workflow') == 'holistic':
        if args.tune or args.set or args.n is not None or args.seeds is not None or args.scenario != 'default':
            parser.error('Holistic protocol uses its config profiles; edit those settings explicitly.')
        if args.method not in ('A', 'B') or (args.dataset or 'synthetic') not in ('synthetic','ihdp','acic'):
            parser.error('Holistic workflow needs --method A or B and --dataset synthetic, ihdp or acic.')
        run_holistic(config, args.config.resolve(), profile=args.profile,
                     dataset=args.dataset or 'synthetic', model=args.method,
                     output=args.output, report_only=args.report_only)
        return
    if args.report_only:
        if not args.config:
            parser.error('--report-only requires --config')
        import matplotlib
        matplotlib.use('Agg')
        from catelib.plotting import report_results
        scenarios = list(config.get('methods', {}))
        if args.scenario != 'default':
            if args.scenario not in scenarios: parser.error('Unknown scenario')
            scenarios = [args.scenario]
        for scenario in scenarios:
            settings = dict(config.get('defaults', {}), **config.get('scenarios', {}).get(scenario, {}))
            folder = args.output or (args.config.parent/settings.get('output','../../results/default')).resolve()
            seeds = args.seeds if args.seeds is not None else settings.get('seeds',[0])
            # Honour output/seeds overrides exactly as the fitting command does.
            for override in args.set:
                key,value = override.split('=',1)
                if key == 'output': folder = Path(json.loads(value))
                elif key == 'seeds': seeds = json.loads(value)
            methods = config['methods'][scenario]
            if args.method:
                if args.method not in methods: parser.error('Method not configured for this scenario')
                methods = [args.method]
            if not methods: continue
            report = report_results(folder, scenario=scenario, expected_methods=methods, expected_seeds=seeds)
            print(f"Report: {report['output']}", flush=True)
        return
    if not args.method:
        parser.error('--method is required unless --report-only is used')
    options=dict(config.get('defaults',{}))
    options.update(config.get('scenarios',{}).get(args.scenario,{}))
    options.update(method=args.method,scenario=args.scenario)
    if args.scenario!='default' and args.scenario not in config.get('scenarios',{}):
        parser.error('Unknown scenario')
    options['parameters']=config.get('parameters',{}).get(args.method,{})
    options['training']=config.get('training',{}).get(args.method,{})
    options['parameters']=dict(options['parameters'],**config.get('scenario_parameters',{}).get(args.scenario,{}).get(args.method,{}))
    if args.dataset: options['dataset']=args.dataset
    if args.n is not None: options['dataset_params']=dict(options.get('dataset_params',{}),n=args.n)
    if args.seeds is not None: options['seeds']=args.seeds
    if args.output: options['output']=str(args.output)
    elif args.config:
        options['output']=str((args.config.parent/options.get('output','../../results/default')).resolve())
    if args.tune:
        if not args.config: parser.error('--tune requires a config with tuning_file')
        spaces=json.loads((args.config.parent/config.get('tuning_file','tuning.json')).read_text())
        options['tuning']=config.get('scenario_tuning',{}).get(args.scenario,{}).get(args.method,spaces[args.method])
    for override in args.set:
        key,value=override.split('=',1)
        target=options
        parts=key.split('.')
        for part in parts[:-1]:target=target.setdefault(part,{})
        target[parts[-1]]=json.loads(value)
    print('\nCATELib: '+args.method,flush=True)
    run(**options)


if __name__=='__main__':
    main()
