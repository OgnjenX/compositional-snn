from compositional_snn.validation import recurrent_check,inhibition_check,stdp_check,ordinary_run_check

def test_recurrent_excitation_survives_reset_and_affects_postsynaptic_cell():
    assert recurrent_check()['passed']

def test_inhibition_suppresses_excitatory_firing():
    assert inhibition_check()['passed']

def test_stdp_has_causal_ltp_and_anticausal_ltd():
    assert stdp_check()['passed']

def test_ordinary_brian2_run_is_active_homeostatic_and_nonsaturated():
    assert ordinary_run_check()['passed']
