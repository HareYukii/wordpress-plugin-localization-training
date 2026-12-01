# WordPress 플러그인 코드 검토 모델

Qwen3.8-27B를 두 단계로 미세 조정한다. 1차에서는 플러그인 소스에서 검토할 파일과 함수를 찾고, 2차에서는 제시된 코드에 대해 0 또는 1로 판정하고 근거를 설명한다.

| 단계 | 실행 파일 | 실행 안내 | 평가 결과 |
| --- | --- | --- | --- |
| 1차 · 위치 탐색 | [train.py](train.py) | [데이터 준비와 학습](docs/training.md) | [최종 평가](results/stage1/staged-20261129-final/final.json) |
| 2차 · 근거 설명 | [train_v2.py](train_v2.py) | [데이터와 실행 절차](tasks/plan.md) | [개발 평가와 체크포인트 선정 근거](results/stage2/sft-v2-20261201-analysis/analysis.md) |

## 디렉터리

| 경로 | 내용 |
| --- | --- |
| [datasets/sft_v2/](datasets/sft_v2/) | 버전별 학습·개발 데이터와 체크섬. 2차 학습에는 [expansion-03](datasets/sft_v2/expansion-03/README.md)을 사용한다. |
| [wordpress-plugin-localization-holdout/](wordpress-plugin-localization-holdout/) | 1차 위치 탐색의 고정 최종 평가 세트와 채점기를 담은 Git 서브모듈 |
| [results/](results/) | `stage1/`과 `stage2/` 아래에 실행별 예측, 점수, 모델 선정 기록을 보관한다. |
| [docs/](docs/) | [미세 조정 설계](docs/finetuning-plan.md), 학습 안내, [1차 결과 요약문(일본어)](docs/teams-stage1-ja.md) |
| [tasks/](tasks/) | 2차 실행 계획, 채점 프롬프트, 작업 기록 |
| [tests/](tests/) | 데이터 준비, 학습·재개, 평가, Pod 종료 처리 테스트 |

학습 실행 파일과 공용 Python 모듈은 루트에 있다. 2차 학습을 재개할 때는 실행 기록에 저장된 소스 파일 6개의 SHA-256을 대조한다.

기존 `log/` 아래의 두 평가 결과 경로는 `results/`의 같은 기록을 가리키는 심볼릭 링크다. 링크를 지원하지 않는 볼륨에 2차 학습 환경을 복사할 때는 `log/staged-20261129-final/`에 링크 대상의 파일을 복사한다.

로컬의 `hourly-backups/`에는 가중치와 로그 백업이 있다. `chekpoint/`는 1차 어댑터 백업을 찾을 때 사용하는 기존 경로다.

## 테스트

학습 의존성이 설치된 Python 환경에서 저장소 루트를 기준으로 실행한다.

```sh
python -m unittest discover -v
```
