import unittest
from weis.dlc_driver.dlc_generator import DLCGenerator, get_dlc_label_for_aep, wrap_180
import os
import copy
import weis.inputs as sch
import numpy as np

class TestIECWind(unittest.TestCase):

    def test_aep_fallback_label_supports_dlc_16(self):
        DLCs = ['1.6']
        np.testing.assert_equal(get_dlc_label_for_aep(DLCs), '1.6')

    def test_n_ws_aep_counts_dlc_16(self):

        ws_cut_in = 4.
        ws_cut_out = 25.
        ws_rated = 10.
        wind_speed_class = 'I'
        wind_turbulence_class = 'B'

        fname_modeling_options = os.path.join(os.path.dirname(os.path.realpath(__file__)), "weis_inputs", "modeling_options_all_dlcs.yaml")
        modeling_options = sch.load_modeling_yaml(fname_modeling_options)

        dlc_opt = copy.deepcopy(modeling_options['DLC_driver']['DLCs'][0])
        dlc_opt['DLC'] = '1.6'
        dlc_opt['ws_bin_size'] = 5

        dlc_generator = DLCGenerator(
            ws_cut_in,
            ws_cut_out,
            ws_rated,
            wind_speed_class,
            wind_turbulence_class,
            modeling_options['DLC_driver']['fix_wind_seeds'],
            modeling_options['DLC_driver']['fix_wave_seeds'],
            modeling_options['DLC_driver']['metocean_conditions'],
            modeling_options['DLC_driver']
        )
        dlc_generator.generate(dlc_opt['DLC'], dlc_opt)

        dlc_label_for_aep = get_dlc_label_for_aep(['1.6'])
        dlc_aep_ws = [c.URef for c in dlc_generator.cases if c.label == dlc_label_for_aep]
        n_ws_aep = len(np.unique(dlc_aep_ws))

        np.testing.assert_equal(n_ws_aep, 6)

    def test_custom_dlc_probabilities_follow_seed_expansion(self):

        ws_cut_in = 4.
        ws_cut_out = 25.
        ws_rated = 10.
        wind_speed_class = 'I'
        wind_turbulence_class = 'B'

        fname_modeling_options = os.path.join(os.path.dirname(os.path.realpath(__file__)), "weis_inputs", "modeling_options_all_dlcs.yaml")
        modeling_options = sch.load_modeling_yaml(fname_modeling_options)

        dlc_opt = copy.deepcopy(modeling_options['DLC_driver']['DLCs'][0])
        dlc_opt.update({
            'DLC': 'Custom',
            'n_seeds': 2,
            'wind_speed': [6.0, 8.0],
            'wave_height': [1.1, 2.2],
            'wave_period': [6.8, 8.8],
            'wave_heading': [0.0, 30.0],
            'probabilities': [0.2, 0.8],
            'yaw_misalign': [0.0],
        })

        dlc_generator = DLCGenerator(
            ws_cut_in,
            ws_cut_out,
            ws_rated,
            wind_speed_class,
            wind_turbulence_class,
            modeling_options['DLC_driver']['fix_wind_seeds'],
            modeling_options['DLC_driver']['fix_wave_seeds'],
            modeling_options['DLC_driver']['metocean_conditions'],
            modeling_options['DLC_driver']
        )
        parked_opt = copy.deepcopy(dlc_opt)  # generate() writes the expanded table back into the options
        dlc_generator.generate(dlc_opt['DLC'], dlc_opt)

        np.testing.assert_equal(dlc_generator.n_cases, 4)
        np.testing.assert_allclose([c.URef for c in dlc_generator.cases], [6.0, 6.0, 8.0, 8.0])
        np.testing.assert_allclose([c.wave_height for c in dlc_generator.cases], [1.1, 1.1, 2.2, 2.2])
        np.testing.assert_allclose([c.wave_period for c in dlc_generator.cases], [6.8, 6.8, 8.8, 8.8])
        np.testing.assert_allclose([c.wave_heading for c in dlc_generator.cases], [0.0, 0.0, 30.0, 30.0])
        np.testing.assert_allclose([c.probability for c in dlc_generator.cases], [0.1, 0.1, 0.4, 0.4])
        np.testing.assert_allclose(sum(c.probability for c in dlc_generator.cases), 1.0)

        # A second, parked Custom DLC: blades feathered and rotor at rest, probabilities kept
        parked_opt.update({'turbine_status': 'parked-idling', 'n_seeds': 1})
        dlc_generator.generate(parked_opt['DLC'], parked_opt)

        operating, parked = dlc_generator.cases[:4], dlc_generator.cases[4:]
        self.assertEqual([c.turbine_status for c in operating], ['operating'] * 4)
        self.assertEqual([c.turbine_status for c in parked], ['parked-idling'] * 2)
        self.assertEqual([c.label for c in parked], ['Custom'] * 2)
        np.testing.assert_allclose([c.pitch_initial for c in parked], 90.0)
        np.testing.assert_allclose([c.rot_speed_initial for c in parked], 0.0)
        np.testing.assert_allclose([c.probability for c in parked], [0.2, 0.8])

    def test_qblade_inputs_of_fatigue_and_parked_dlcs(self):
        this_dir = os.path.dirname(os.path.realpath(__file__))
        DLC_driver = sch.load_modeling_yaml(os.path.join(this_dir, "weis_inputs", "modeling_options_all_dlcs.yaml"))['DLC_driver']

        def qblade_inputs(label):
            dlc_generator = DLCGenerator(4., 25., 10., 'I', 'B', dlc_driver_options=DLC_driver, metocean=DLC_driver['metocean_conditions'])
            dlc_opt = next(opt for opt in DLC_driver['DLCs'] if opt['DLC'] == label)
            dlc_generator.generate(label, dict(dlc_opt))
            return dlc_generator.qblade_case_inputs[0], dlc_generator.metocean

        # The wind is turned with the nacelle, wind and wave directions have the same sign in QBlade
        fatigue, metocean = qblade_inputs('1.2')
        n_cases = len(np.unique(fatigue[('QSim', 'HORANGLE')]['vals']))
        n_seeds = len(fatigue[('QSim', 'HORANGLE')]['vals']) // n_cases
        wind, wave = [wrap_180(np.repeat(metocean[k][:n_cases], n_seeds)) for k in ('wind_direction_fatigue', 'wave_direction_fatigue')]
        np.testing.assert_allclose(fatigue[('QSim', 'HORANGLE')]['vals'], wind)
        np.testing.assert_allclose(fatigue[('QSim', 'INITIAL_YAW')]['vals'], wrap_180(-wind))
        np.testing.assert_allclose(fatigue[('QBladeOcean', 'DIRMEAN')]['vals'], wave)

        for label in ['6.1', '6.2', '6.3', '6.4']:
            self.assertIn(('QSim', 'INITIAL_PITCH'), qblade_inputs(label)[0])

    def test_generator(self):

        # Wind turbine inputs that will eventually come in from somewhere
        ws_cut_in = 4.
        ws_cut_out = 25.
        ws_rated = 10.
        wind_speed_class = 'I'
        wind_turbulence_class = 'B'

        # Load modeling options file
        this_dir               = os.path.dirname( (__file__) )
        fname_modeling_options = os.path.join(os.path.dirname(os.path.realpath(__file__)), "weis_inputs", "modeling_options_all_dlcs.yaml")
        modeling_options = sch.load_modeling_yaml(fname_modeling_options)
        
        # Extract user defined list of cases
        DLCs = modeling_options['DLC_driver']['DLCs']
        
        # Initialize the generator
        fix_wind_seeds = modeling_options['DLC_driver']['fix_wind_seeds']
        fix_wave_seeds = modeling_options['DLC_driver']['fix_wave_seeds']
        metocean = modeling_options['DLC_driver']['metocean_conditions']
        dlc_generator = DLCGenerator(
            ws_cut_in, 
            ws_cut_out, 
            ws_rated, 
            wind_speed_class, 
            wind_turbulence_class, 
            fix_wind_seeds, 
            fix_wave_seeds, 
            metocean,
            modeling_options['DLC_driver']
            )

        # Generate cases from user inputs
        for i_DLC in range(len(DLCs)):
            DLCopt = DLCs[i_DLC]
            dlc_generator.generate(DLCopt['DLC'], DLCopt)
            

        np.testing.assert_equal(dlc_generator.cases[11].URef, ws_cut_out)
        np.testing.assert_equal(dlc_generator.n_cases, 481)

        # Determine wind speeds that will be used to calculate AEP (using DLC AEP or 1.1)
        DLCs = [i_dlc['DLC'] for i_dlc in modeling_options['DLC_driver']['DLCs']]
        if 'AEP' in DLCs:
            DLC_label_for_AEP = 'AEP'
        else:
            DLC_label_for_AEP = '1.1'
        dlc_aep_ws = [c.URef for c in dlc_generator.cases if c.label == DLC_label_for_AEP]
        n_ws_aep = len(np.unique(dlc_aep_ws))

        np.testing.assert_equal(n_ws_aep, 12)
        
if __name__ == "__main__":
    unittest.main()
