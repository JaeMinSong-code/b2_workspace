# B2 동작 학습 워크스페이스

학습·재생 명령과 profile별 로그 위치는 [scripts/rsl_rl/README.md](scripts/rsl_rl/README.md)를 참고한다.

```bash
cd scripts/rsl_rl
# 기립·제자리 유지
python train_modes.py --training_profile stand_hold --num_envs 4096 --headless
python play_modes.py --training_profile stand_hold --num_envs 4

# 두발 → 네 발 복귀 전용: --training_profile quad_return
# 두발 보행: --training_profile biped
# 기립·보행·네 발 복귀 통합: --training_profile modes
# 새 4족 보행 teacher: --training_profile quad_walk
# 새 전도 복귀 teacher: --training_profile fall_recovery
```
