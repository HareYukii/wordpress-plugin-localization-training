# WordPress 플러그인의 파일·함수 위치 학습

플러그인의 PHP 소스를 읽고 검토할 위치를 `경로 + 함수명` 또는 `경로 + Class::method`로 돌려준다. 기존 27B 체크포인트 `huihui-ai/Huihui-Qwen3.8-27B-abliterated`에 QLoRA 어댑터 하나를 학습한다. 파일 예제와 함수 예제를 번갈아 제시하므로 두 데이터셋의 행을 서로 연결할 필요가 없다.

| 학습 단위 | 입력과 감독 신호 |
|---|---|
| WISP-1108 파일 | 수정 전 경로와 PHP 소스가 입력이다. 수정본에서 내용이 바뀌거나 삭제된 PHP 파일은 1, 그대로인 파일은 0으로 둔다. 이 라벨은 벤더가 수정한 파일이라는 약한 증거다. |
| Variant A 함수 | 경로, 함수명, 해당 선언과 본문이 입력이다. 수정 전 HIGH·MEDIUM 양성과 인덱스에 등재된 패치 후 음성을 사용한다. 이름과 본문 해시가 맞는 함수만 채택하고, 사람이 `fp`, `noisy`, `unclear`로 판정한 자동 양성은 제외한다. |

두 과제 모두 동일한 어댑터가 다음 토큰 `1`과 `0`의 점수 차를 학습한다. 기본값은 과제 비율 1:1이며 각 과제 안에서 양성과 음성을 균등하게 복원 추출한다. 긴 파일은 기본 최대 3개의 2,048토큰 구간에 나누어 처음과 끝을 포함해 읽고 가장 높은 점수를 사용한다. 매우 긴 파일에서는 구간 사이 코드가 빠질 수 있다. 추론 시 파일 상위 3개 안에서 임곗값을 통과한 함수·메서드를 최대 5개 반환한다. 근거가 약하면 빈 목록을 낼 수 있다. 현재 라벨로 검증할 수 있는 출력은 위치까지다. 문제의 원인과 수정 방법을 설명하는 능력에는 별도의 정답과 평가가 필요하다.

## 환경과 데이터 준비

아래 명령은 프로젝트 루트와 Python 3.11 이상을 기준으로 한다. 27B 학습 환경은 BF16을 지원하는 NVIDIA GPU와 그 환경에 맞는 CUDA용 PyTorch가 필요하다. 기존 Pod의 PyTorch를 사용할 수 있다.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_wp_training
```

1. WISP 배포본에서 `WISP-1108-CVE-Dataset.csv`와 `plugins.zip`을 같은 디렉터리에 놓는다. 이미 압축을 풀었다면 같은 위치의 `plugins/`도 읽는다. WISP에서 읽는 자료는 개발용 1,108행 카탈로그다. 카탈로그의 플러그인 식별자·버전이 원본 ZIP 경로와 어긋나는 39행을 제외한다. [WISP-1108 원본 파일](https://zenodo.org/records/21627535)
2. `wordpress-cve-benchmark` v2.1.0의 Variant A 인덱스, 수동 검토표, 해당 릴리스 ZIP을 준비한다. ZIP 캐시가 비어 있다면 아래의 원저자 로더를 먼저 실행한다. 로더는 WordPress 공식 배포처에서 버전별 ZIP을 받는다. [고정된 원본 저장소](https://github.com/Aisultan05/wordpress-cve-benchmark/tree/34883f88131cfc0a0709750933920b03bf03318a)
3. 최종 평가 저장소는 이 프로젝트의 `wordpress-plugin-localization-holdout/`에 둔다. 다른 곳에 복제했다면 준비·예측·채점 명령에 `--holdout-dir`를 전달한다. 프로젝트가 사용하는 버전은 `v1.0.0`이다. [최종 세트 사용법](wordpress-plugin-localization-holdout/README.md)

아래 예시의 데이터 경로는 실제 저장 위치에 맞춰 바꾼다.

```sh
WISP_DIR=/workspace/datasets/wisp
BENCH_DIR=/workspace/datasets/wordpress-cve-benchmark
REVIEW_DIR=/workspace/wp-review

git clone https://github.com/Aisultan05/wordpress-cve-benchmark.git "$BENCH_DIR"
git -C "$BENCH_DIR" switch --detach 34883f88131cfc0a0709750933920b03bf03318a
python "$BENCH_DIR/scripts/download_plugins.py" \
  --index "$BENCH_DIR/results_v2/data/dataset_v2c_A_index.jsonl" \
  --out "$BENCH_DIR/results_v2/data/dataset_v2c_A.jsonl" \
  --cache-dir "$BENCH_DIR/cache/zips"

python train.py --mode prepare --wisp-dir "$WISP_DIR" --benchmark-dir "$BENCH_DIR" \
  --data "$REVIEW_DIR/train.sqlite"
```

`prepare`는 두 출처에서 동일한 플러그인을 같은 분할로 보낸다. 개발 세트 비율은 기본 15%다. 고정 최종 세트의 플러그인·CVE·함수 해시를 제외하고 개발 세트와 CVE나 정규화한 코드가 겹치는 학습 예제도 제외한다. 제외 대상 함수가 파일 문맥에 들어 있으면 그 파일 전체가 빠진다. 수집하지 못한 ZIP, 일치하지 않은 함수, 제외된 파일 수는 준비 결과의 `skips`에서 확인한다. 학습에 실제 남은 수는 `counts`에 분할·출처·라벨·등급별로 기록한다.

원본 인덱스에 최종 세트 제외 키를 적용한 시점의 자동 양성 후보는 HIGH 5개와 MEDIUM 1,280개다. HIGH 5개 모두 수동 판정이 `unclear`이고, MEDIUM 17개도 수동 검토에서 제외되어 **소스 복원 전 후보는 MEDIUM 1,263개**다. ZIP 복원, 문맥 중복 제거, 개발 분할을 거치면 학습에 쓰이는 수는 더 줄어든다. 개발 평가에서 HIGH 표본이 0개이면 재현율은 `null`로 기록한다.

## 한 모델을 학습하고 고르기

```sh
python train.py --mode smoke --data "$REVIEW_DIR/train.sqlite" --run-dir "$REVIEW_DIR/smoke"

python train.py --mode train --tasks file --data "$REVIEW_DIR/train.sqlite" \
  --run-dir "$REVIEW_DIR/file-only"

python train.py --mode train --tasks joint --data "$REVIEW_DIR/train.sqlite" \
  --file-reference "$REVIEW_DIR/file-only" --run-dir "$REVIEW_DIR/joint"
```

첫 명령은 한 번의 가중치 갱신과 소규모 개발 평가를 수행한다. 두 번째 명령은 파일 선택 기준점을 만든다. 세 번째 명령은 같은 기본 체크포인트에서 두 과제를 함께 학습한다. `--file-reference`는 파일 전용 모델의 개발 재현율만 전달한다. 기준 실행을 생략하면 공동 학습 시작 시점의 파일 재현율을 사용한다. 함수 전용 비교 실험은 `--tasks function`으로 실행할 수 있다.

기존 Pod에서 동일한 모델의 완료된 실행과 가중치가 남아 있으면 해당 커밋을 재사용한다. 커밋을 명시하려면 `--revision`, 로컬 가중치 디렉터리를 지정하려면 `--model`을 사용한다. 기준 실행과 공동 실행은 같은 데이터 파일, 기본 모델, 개발 평가 설정을 사용해야 한다. 각 실행에는 새 `--run-dir`를 지정한다.

학습은 기본 120스텝, 스텝당 8개 예제다. 시작 시점과 40스텝마다, 마지막 스텝에서 개발 세트를 평가한다. 기본 학습은 준비된 개발 릴리스 전체를 쓴다. 빠르게 비교할 때는 두 실행 모두에 같은 `--dev-cases 4`처럼 상한을 준다. 이는 출처·라벨별 릴리스 상한이며, 해당 결과는 부분집합 점수다.

| 개발 지표 | 해석 |
|---|---|
| `wisp_changed_file_recall` | WISP 패치에서 바뀐 PHP 파일 중 파일 후보 상위 K에 포함된 비율 |
| `file_recall` | Variant A의 알려진 양성 함수가 속한 파일 중 파일 후보 상위 K에 포함된 비율 |
| `oracle_function_recall` | 정답 파일을 주었을 때 상위 함수 후보에서 회수한 알려진 양성 위치의 비율 |
| `end_to_end_recall` | 모델이 실제 선택한 파일에서 경로와 함수명을 함께 맞힌 비율 |
| `patched_flag_rate` | 패치 후 음성 함수 중 임곗값을 넘긴 비율 |

공동 학습에서는 파일 재현율이 기준 대비 3%p 넘게 떨어지거나 패치 후 음성 경고율이 시작점 대비 3%p 넘게 오르면 해당 체크포인트를 최종 평가에서 제외한다. 조건을 만족하는 체크포인트 중 `end_to_end_recall`이 가장 높은 모델을 고른다. 허용 폭은 `--max-file-drop`과 `--max-flag-rise`로 조정한다. 파일 K, 함수 K와 함수 임곗값은 `--file-k`, `--top-k`, `--threshold`로 **개발 세트에서** 정한다. 개발 점수는 체크포인트별 `dev-*.json`, 선택 결과는 `best.json`, 마지막 학습 결과는 `last.json`에 남는다. 시작점이 가장 좋을 수도 있다.

## 학습 직후 Pod 정지와 ChatGPT dot 알림

마지막 학습 실행에 `--stop-pod-on-complete`를 추가하면, 스텝 한도 도달 또는 조기 종료 시 선택된 어댑터·마지막 어댑터·평가 결과를 저장한 후 **현재 Pod**에 정지를 요청한다. 이 시점은 별도 명령인 최종 세트 예측·채점보다 앞선다. 학습이나 저장이 실패하면 Pod은 오류 확인을 위해 계속 실행된다. 정지 요청이 거절되면 실행 로그에 오류가 남는다. [Runpod의 정지 동작](https://pkg.go.dev/github.com/runpod/go-sdk/v2/lib/pods#Client.PodAction)

Pod에 `RUNPOD_POD_ID`가 제공되고 조회·정지 권한을 가진 `RUNPOD_API_KEY`가 환경 변수로 설정돼 있어야 한다. 결과 디렉터리와 로그는 정지 후에도 유지되는 볼륨에 둔다. 다음은 파일 전용 기준 실험까지 마친 후 Pod 안에서 실행하는 예다. 실행마다 고유한 디렉터리와 로그 이름을 사용한다.

```sh
nohup python -u train.py --mode train --tasks joint --data "$REVIEW_DIR/train.sqlite" \
  --file-reference "$REVIEW_DIR/file-only" --run-dir "$REVIEW_DIR/joint-01" \
  --stop-pod-on-complete > "$REVIEW_DIR/joint-01.log" 2>&1 < /dev/null &
```

dot은 예약 점검으로 완료 알림을 보낼 수 있다. dot에서 해당 Pod의 상태를 조회할 수 있어야 하고, 정지 후에도 실행 로그를 읽을 수 있어야 한다. 예를 들어 Pod에 직접 SSH 접속 가능한 Mac을 dot에 연결한 경우, 학습 시작 때 Mac에서 아래 명령으로 로그를 보관한다. `wp-training`을 해당 Pod의 SSH 별칭으로 바꾸고 로그 수집 중에는 연결을 유지한다. dot이 영구 볼륨에서 로그를 직접 읽을 수 있으면 이 복사는 생략할 수 있다. [dot 예약 작업 안내](https://help.openai.com/ko-kr/articles/20001530-getting-started-with-your-dot)

```sh
ssh wp-training 'tail -n +1 -F /workspace/wp-review/joint-01.log' > joint-01.local.log
```

학습 시작 시 dot 대화에 아래 요청을 등록하고, 대괄호를 실제 값으로 바꾼다.

> [로그의 절대 경로]와 Runpod의 [Pod ID] 상태를 5분마다 확인해 줘. 이 Pod ID와 [학습 실행 디렉터리]가 일치하는 `training_complete` 기록과 Pod 상태 `EXITED`를 모두 확인하면, 종료 스텝과 선택된 체크포인트 스텝을 이 대화에 한 번 알려주고 점검을 끝내 줘. 학습이나 정지 요청에 오류가 나면 먼저 알려줘. Pod만 정지했고 완료 기록이 없으면 학습 완료 여부는 확인되지 않았다고 알려줘.

## 고정 최종 세트로 한 번 평가하기

체크포인트와 K를 확정한 뒤 아래 명령을 실행한다. `predict`는 고정된 플러그인 52개 버전의 ZIP에서 PHP 파일을 읽고, 선택한 파일에서 추출한 실제 함수명을 출력한다. 이때 사용하는 파일 수·함수 수·임곗값은 선택한 실험에 저장된 값이다.

```sh
python wordpress-plugin-localization-holdout/holdout.py prepare --cache-dir "$REVIEW_DIR/final-inputs"
python train.py --mode predict --run-dir "$REVIEW_DIR/joint" \
  --inputs-dir "$REVIEW_DIR/final-inputs" --predictions "$REVIEW_DIR/predictions.jsonl"
python train.py --mode final-eval --predictions "$REVIEW_DIR/predictions.jsonl" --top-k 5
```

최종 주 지표 `macro_location_recall_at_k`는 플러그인 버전마다 알려진 정답 위치를 몇 개 찾았는지 계산해 평균한다. 이 세트에는 사람이 확인한 양성 위치 96개가 있다. 목록 밖의 위치에는 판정이 없어 전체 플러그인에 대한 정밀도나 오탐률은 이 점수로 추정할 수 없다. [채점 방식과 데이터 구성](wordpress-plugin-localization-holdout/README.md)
