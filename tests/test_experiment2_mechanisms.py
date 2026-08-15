from compositional_snn.experiment2_validation import (recurrent_check,inhibition_check,stdp_check,competition_check,
                                                       inhibitory_stdp_check,condition_health_checks)

def test_recurrent_excitation(): assert recurrent_check()['passed']
def test_inhibitory_suppression(): assert inhibition_check()['passed']
def test_excitatory_stdp_both_signs(): assert stdp_check()['passed']
def test_heterosynaptic_resource_competition(): assert competition_check()['passed']
def test_inhibitory_stdp_expected_directions(): assert inhibitory_stdp_check()['passed']
def test_all_factorial_conditions_are_healthy_before_outcomes():
    assert all(x['passed'] for x in condition_health_checks().values())
