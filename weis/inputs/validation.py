import os
import logging
import jsonmerge
import wisdem.inputs
import wisdem.inputs.validation as wisval
import rosco.toolbox.inputs
from openfast_io.FileTools import remove_numpy

logger = logging.getLogger("wisdem/weis")

froot_wisdem           = os.path.dirname(wisdem.inputs.__file__)
fschema_model_wisdem   = os.path.join(froot_wisdem, 'modeling_schema.yaml')
fschema_opt_wisdem     = os.path.join(froot_wisdem, 'analysis_schema.yaml')

froot_rosco            = os.path.dirname(rosco.toolbox.inputs.__file__)
fschema_model_rosco    = os.path.join(froot_rosco, 'toolbox_schema.yaml')

froot           = os.path.dirname(os.path.realpath(__file__))
fdefaults_geom  = os.path.join(froot, 'geometry_defaults.yaml')
fschema_geom    = os.path.join(froot, 'geometry_schema.yaml')
fschema_model   = os.path.join(froot, 'modeling_schema.yaml')
fschema_opt     = os.path.join(froot, 'analysis_schema.yaml')

fschema_openfast       = os.path.join(froot, 'openfast_schema.yaml')
fschema_qblade         = os.path.join(froot, 'qblade_schema.yaml')
#---------------------
def load_default_geometry_yaml():
    return wisval.load_yaml(fdefaults_geom)

def get_geometry_schema():
    wisdem_schema = wisval.get_geometry_schema()
    weis_schema   = wisval.load_yaml(fschema_geom)
    merged_schema = jsonmerge.merge(wisdem_schema, weis_schema)
    return merged_schema

def load_geometry_yaml(finput):
    merged_schema = get_geometry_schema()
    return wisval._validate(finput, merged_schema, defaults=True, restrictive=False)

def write_geometry_yaml(instance, foutput):
    merged_schema = get_geometry_schema()
    wisval._validate(instance, merged_schema, restrictive=False, removal=False, defaults=False)
    sfx_str = '.yaml'
    if foutput[-5:] == sfx_str:
        sfx_str = ''
    wisval.write_yaml(instance, foutput+sfx_str)
    
def get_modeling_schema():
    wisdem_schema = wisval.load_yaml(fschema_model_wisdem)
    rosco_schema  = wisval.load_yaml(fschema_model_rosco)
    openfast_schema = wisval.load_yaml(fschema_openfast)
    qblade_schema = wisval.load_yaml(fschema_qblade)
    weis_schema   = wisval.load_yaml(fschema_model)

    # Merge ROSCO options and update modeling
    merged_rosco_schema = jsonmerge.merge(rosco_schema['properties']['controller_params'], weis_schema['properties']['ROSCO'])
    merged_rosco_schema['properties']['linmodel_tuning'] = rosco_schema['properties']['linmodel_tuning']
    weis_schema['properties']['ROSCO'].update(merged_rosco_schema)

    # Update WEIS schema with OpenFAST schema
    weis_schema['properties']['OpenFAST'].update( openfast_schema['properties']['OpenFAST'] )
    
    # Update WEIS schema with QBlade schema
    weis_schema['properties']['QBlade'].update( qblade_schema['properties']['QBlade'] )

    # Update WEIS schema with WISDEM schema
    merged_schema = jsonmerge.merge(weis_schema, wisdem_schema)

    return merged_schema

def load_modeling_yaml(finput):
    weis_schema = get_modeling_schema()
    return wisval._validate(finput, weis_schema, defaults=True, restrictive=False)

def write_modeling_yaml(instance, foutput):
    weis_schema = get_modeling_schema()
    
    instance2 = wisval.simple_types(instance)
    instance2 = remove_numpy(instance2)

    wisval._validate(instance2, weis_schema, restrictive=False, removal=True, defaults=False, rank_0=True)

    # Ensure the output filename does not end with .yaml or .yml
    if foutput.endswith(".yaml"):
        foutput = foutput[:-5]
    elif foutput.endswith(".yml"):
        foutput = foutput[:-4]
    sfx_str = "-modeling.yaml"

    wisval.write_yaml(instance2, foutput + sfx_str)
    return foutput + sfx_str
    
def get_analysis_schema():
    wisdem_schema = wisval.load_yaml(fschema_opt_wisdem)
    weis_schema   = wisval.load_yaml(fschema_opt)
    merged_schema = jsonmerge.merge(wisdem_schema, weis_schema)
    return merged_schema

def check_angle_units(instance):
    """Warn if an active angle limit looks like a value in radians, the unit of these limits in WEIS 1.x"""
    dv = instance['design_variables']
    twist = dv['blade']['aero_shape']['twist']
    stall = instance['constraints']['blade']['stall']
    limits = [('twist', twist, ['max_decrease', 'max_increase', 'cap_twist_root'], 0.35),
              ('stall margin', stall, ['margin'], 0.35),
              ('cone', dv['hub']['cone'], ['lower_bound', 'upper_bound'], 0.35),
              ('uptilt', dv['drivetrain']['uptilt'], ['lower_bound', 'upper_bound'], 0.35)]
    for theta in dv['floating']['joints']['theta_coordinate']:
        limits.append(('theta_coordinate', theta, ['lower_bound', 'upper_bound'], 6.3))

    for name, entry, keys, max_rad in limits:
        if entry['flag'] and any(0.0 < abs(entry.get(key, 0.0)) < max_rad for key in keys):
            logger.warning(f'WARNING: The limits of {name} in the analysis options are very small. The unit is deg since WEIS 2.0, it was rad before.')

def load_analysis_yaml(finput):
    merged_schema = get_analysis_schema()
    if not isinstance(finput, dict):
        finput = wisval.load_yaml(finput)
    # The defaults of the schema are only applied to a list of user-defined merit figures
    if isinstance(finput.get('merit_figure_user'), dict):
        finput['merit_figure_user'] = [finput['merit_figure_user']]
    # A user-defined merit figure replaces the standard one
    if any(merit_figure.get('name', '') != '' for merit_figure in finput.get('merit_figure_user') or []):
        finput['merit_figure'] = 'none'
    instance = wisval._validate(finput, merged_schema, defaults=True, restrictive=True)
    check_angle_units(instance)
    return instance

def write_analysis_yaml(instance, foutput):
    merged_schema = get_analysis_schema()
    ## Temporary fix to handle the fact that merit_figure is a list in the schema but a scalar in the instance. This should be resolved by updating the schema to allow for both cases.
    if isinstance(instance['merit_figure'], list):
        instance['merit_figure'] = instance['merit_figure'][0]
    wisval._validate(instance, merged_schema, restrictive=True, removal=True, defaults=False, rank_0=True)

    # Ensure the output filename does not end with .yaml or .yml
    if foutput.endswith(".yaml"):
        foutput = foutput[:-5]
    elif foutput.endswith(".yml"):
        foutput = foutput[:-4]

    sfx_str = "-analysis.yaml"
    wisval.write_yaml(instance, foutput + sfx_str)
    return foutput + sfx_str


def make_paths_absolute(data, base_dir=None):
    """Recursively convert relative paths in a nested dict/list to absolute paths.

    Any string value that contains ``/`` or ``\\`` and is not already an
    absolute path is joined with *base_dir* and resolved to an absolute path.
    This is useful when loading YAML configuration files that contain
    relative references to other files or directories.

    Parameters
    ----------
    data : dict, list, or str
        The data structure to process (typically the result of
        ``yaml.safe_load``).
    base_dir : str, optional
        The directory that relative paths are relative to.  Defaults to
        the current working directory.

    Returns
    -------
    data : dict, list, or str
        A copy of the input with relative paths replaced by absolute paths.
    """
    if base_dir is None:
        base_dir = os.getcwd()

    if isinstance(data, dict):
        return {k: make_paths_absolute(v, base_dir) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_paths_absolute(item, base_dir) for item in data]
    elif isinstance(data, str):
        if ("/" in data or "\\" in data) and not os.path.isabs(data):
            return os.path.abspath(os.path.join(base_dir, data))
        return data
    else:
        return data
