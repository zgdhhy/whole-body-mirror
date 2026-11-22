"""The policy viewer's CLI accepts the supported test inputs."""
import sys

import pytest

from policy_arena.cli import main


@pytest.mark.parametrize('subcommand', ['view', 'eval', 'info', 'snapshot'])
def test_help_omits_removed_resource_flags(monkeypatch, capsys, subcommand):
    monkeypatch.setattr(sys, 'argv', ['arena', subcommand, '--help'])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    output = capsys.readouterr().out
    assert '--policy' in output and '--motions' in output
    assert '--replay' not in output and '--library' not in output


@pytest.mark.parametrize('subcommand', ['view', 'eval', 'info', 'snapshot'])
@pytest.mark.parametrize('option', ['--replay', '--library'])
def test_cli_rejects_removed_resource_flags(monkeypatch, option, subcommand):
    monkeypatch.setattr(sys, 'argv', ['arena', subcommand, option, 'unused'])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2


def test_view_loads_explicit_policy_and_motion_paths(workspace, monkeypatch):
    from policy_arena.ui import web

    loaded = {}

    class CaptureUI:
        def __init__(self, arena, **options):
            loaded['arena'] = arena

        def run(self):
            loaded['started'] = True

    monkeypatch.setattr(web, 'WebUI', CaptureUI)
    monkeypatch.setenv('ARENA_LIBRARY', str(workspace))
    monkeypatch.setattr(sys, 'argv', [
        'arena', 'view', '--ui', 'web', '--policy', str(workspace / 'plugin_policy'),
        '--motions', str(workspace / 'stand.npz'),
    ])
    main()
    arena = loaded['arena']
    assert loaded['started']
    assert len(arena.agents) == 1 and arena.agents[0].name == 'hold'
    assert arena.clip_name == 'stand' and arena.agents[0].error is None
    assert not hasattr(arena, "library")


def test_evaluation_job_loads_only_the_selected_policies(workspace):
    from policy_arena.arena import ArenaCfg
    from policy_arena.cli import _eval_clip

    rows = _eval_clip(([str(workspace / 'plugin_policy')], str(workspace / 'stand.npz'), 0,
                       ArenaCfg(on_end='stop', reset_on_fall=True)))
    assert len(rows) == 1 and rows[0]['agent'] == 'hold'
    assert rows[0]['clip'] == 'stand' and rows[0]['error'] == ''
    assert rows[0]['steps'] > 0


def test_builder_loads_policy_and_selected_clip(workspace):
    from policy_arena.arena import ArenaCfg
    from policy_arena.cli import _build

    arena = _build([str(workspace / 'plugin_policy')], [str(workspace / 'stand.npz')], ArenaCfg())
    assert len(arena.agents) == 1 and arena.agents[0].kind == 'plugin'
    assert arena.agents[0].error is None and arena.clip_name == 'stand'


def test_list_subcommand_is_removed(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['arena', 'list'])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2


def test_environment_does_not_resolve_resource_names(workspace, monkeypatch):
    from policy_arena.arena import Arena

    monkeypatch.setenv('ARENA_LIBRARY', str(workspace))
    monkeypatch.chdir(workspace.parent)
    with pytest.raises(FileNotFoundError):
        Arena().add_policy('plugin_policy')
    with pytest.raises(FileNotFoundError):
        Arena().open_motions('stand.npz')
