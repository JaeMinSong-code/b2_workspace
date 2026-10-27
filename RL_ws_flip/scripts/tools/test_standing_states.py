"""CPU validation of state-bank rejection and partial actuator history seeding."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import sys
import unittest
from unittest.mock import patch
import torch
root=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'scripts/rsl_rl'))
from _support.quad_return import biped_bank_for_checkpoint, prepare_training
spec=importlib.util.spec_from_file_location('standing_states',root/'source/B2_Lab/B2_Lab/tasks/direct/b2_modes/standing_states.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class StandingStatesTests(unittest.TestCase):
    def test_biped_resume_preserves_bank_and_legacy_reset_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'source/model_4.pt'
            params = checkpoint.parent/'params'
            params.mkdir(parents=True)
            checkpoint.touch()
            (params/'env.yaml').write_text('gait_enabled: true\n')
            self.assertIsNone(biped_bank_for_checkpoint(checkpoint))
            (params/'env.yaml').write_text('standing_states_path: /old/location/standing_states.pt\n')
            with self.assertRaises(FileNotFoundError):
                biped_bank_for_checkpoint(checkpoint)
            bank = params/'standing_states.pt'
            bank.write_bytes(b'test bank copy')
            bank.with_suffix('.json').write_text('{"source_checkpoint": "stand_hold/model.pt"}')
            self.assertEqual(biped_bank_for_checkpoint(checkpoint), bank)
            args = SimpleNamespace(training_profile='biped', log_root=str(Path(tmp)/'new'),
                                   resume_path=str(checkpoint), state_bank=None, stand_checkpoint=None)
            with patch('_support.quad_return.subprocess.run') as collect:
                prepare_training(args)
                collect.assert_not_called()
            self.assertEqual(Path(args.state_bank).read_bytes(), bank.read_bytes())
            self.assertEqual(Path(args.state_bank).with_suffix('.json').read_text(), bank.with_suffix('.json').read_text())

    def test_biped_fresh_training_collects_selected_stand_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'stand/model_9.pt'
            checkpoint.parent.mkdir()
            checkpoint.touch()
            args = SimpleNamespace(training_profile='biped', log_root=str(Path(tmp)/'new'),
                                   resume_path=None, state_bank=None, stand_checkpoint=str(checkpoint),
                                   device='cuda:0', seed=42)
            def collected(command, **kwargs):
                self.assertIn('_support.collect_stand_states', command)
                self.assertEqual(command[command.index('--checkpoint')+1], str(checkpoint))
                Path(command[command.index('--output')+1]).write_bytes(b'collected')
                return SimpleNamespace(returncode=0)
            with patch('_support.quad_return.subprocess.run', side_effect=collected):
                prepare_training(args)
            self.assertEqual(Path(args.state_bank).read_bytes(), b'collected')
            self.assertEqual(Path(args.state_bank).parent.parent, Path(args.prepared_run))

    def test_bank_validation(self):
        bank={k:torch.zeros(256,width) for k,width in module.FIELDS.items()}
        bank.update(version=1,source_profile='stand_hold',joint_names=['joint']*12,step_dt=.02)
        bank['root_state'][:,3]=1
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bank.pt'
            torch.save(bank,path)
            self.assertEqual(len(module.load_standing_states(path,bank['joint_names'],.02)['root_state']),256)
            with self.assertRaises(FileNotFoundError):module.load_standing_states(Path(tmp)/'missing.pt')
            with self.assertRaises(ValueError):module.load_standing_states(path,['wrong']*12,.02)
            with self.assertRaises(ValueError):module.load_standing_states(path,bank['joint_names'],.01)
            bank['actions'][0,0]=float('nan');torch.save(bank,path)
            with self.assertRaises(ValueError):module.load_standing_states(path)
            bank['actions'][0,0]=0
            bank['root_state']=bank['root_state'][:12];torch.save(bank,path)
            with self.assertRaises(ValueError):module.load_standing_states(path)

    def test_partial_seed_preserves_other_rows_and_pointer(self):
        actuator=SimpleNamespace()
        for name in ('positions_delay_buffer','velocities_delay_buffer','efforts_delay_buffer'):
            ring=SimpleNamespace(_buffer=torch.ones(4,8,12)*7,_pointer=2,
                                 _num_pushes=torch.full((8,),20),max_length=4,batch_size=8)
            setattr(actuator,name,SimpleNamespace(_circular_buffer=ring))
        ids=torch.tensor([1,5]);target=torch.randn(2,12)
        module.seed_delayed_targets(actuator,ids,target)
        for name in ('positions_delay_buffer','velocities_delay_buffer','efforts_delay_buffer'):
            ring=getattr(actuator,name)._circular_buffer
            torch.testing.assert_close(ring._buffer[:,[0,2,3,4,6,7]],torch.full((4,6,12),7.))
            self.assertEqual(ring._pointer,2)
            self.assertTrue(ring._num_pushes[[0,2,3,4,6,7]].eq(20).all())
            expected=target if name.startswith('positions') else torch.zeros_like(target)
            torch.testing.assert_close(ring._buffer[:,ids],expected.unsqueeze(0).expand(4,-1,-1))


if __name__=='__main__':unittest.main()
