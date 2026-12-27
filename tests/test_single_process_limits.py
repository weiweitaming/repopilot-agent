import pytest
from test_entry_agent import scan, analyze_stages, URL, SOURCE
from repopilot.master_agent import select_goal
from repopilot.stage_analyzer import distributed_launcher


@pytest.mark.parametrize('args', ['--nodes 4 --ngpus 8', '--ngpus=2 --nodes=3',
                                   '--nproc_per_node=4', '--world-size 2', '--num-nodes 2 --gpus-per-node 1'])
def test_explicit_multi_process_job_is_not_a_local_command(args):
    files = {'README.md':'## Training\npython submit.py '+args, 'submit.py':SOURCE}
    profile = scan(files=files, goal='training', single_process=True,
                   chooser=lambda ctx, actions: actions[0])
    dag = analyze_stages(profile)
    state = dict(request=dict(repository_url=URL,goal='training',single_process=True),
                 reproduction_dag=dag.model_dump(),notes=[])
    assert select_goal(state)['target_stages'] == []
    state['request']['single_process'] = False
    assert select_goal(state)['target_stages'] == ['command:README.md:2']


@pytest.mark.parametrize('args', ['--nodes 4', '--num-nodes 12', '--ngpus 8', '--nodes=1 --ngpus=1',
                                  '--num-workers 8', '-- --world-size 4'])
def test_no_inference_from_graph_size_gpu_count_or_workers(args):
    assert not distributed_launcher('python train.py '+args)
