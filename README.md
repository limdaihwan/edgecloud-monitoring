# edgecloud-monitoring

[![tests](https://github.com/limdaihwan/edgecloud-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/limdaihwan/edgecloud-monitoring/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/github/1500965817.svg)](https://doi.org/10.5281/zenodo.25354401)

Reference implementation and reproduction code for

> D. H. Lim, M. Baslam, J. Moon, J. Lee, H. Hwang, *Design and Implementation of an Intelligent Real-Time Monitoring
> and Anomaly Detection System Based on Edge–Cloud Architecture*, submitted to *Applied Sciences* (extended version of
> the ECICE 2026 paper T260172).

엣지–클라우드 실시간 모니터링·이상탐지 시스템의 참조 구현입니다. Python 패키지 이름은 `v2h_edgecloud`, 명령은 `v2h-edgecloud`입니다.

- **엣지:** 1분 V2H 디스패치, TCN-AE + EVT/POT 탐지, 물리 잔차 검사, 하트비트 감독기, 서명 OTA, 하드 인터록
- **클라우드:** 학습, 임계값 보정, 모델 배포
- **실험:** 논문의 V2H 표와 그림을 고정 시드로 다시 만듭니다.

V2H 결과는 모두 시뮬레이션이며 실측 V2H 데이터가 아닙니다. 공개 벤치마크(SWaT, SMD, CWRU) 결과는 학회판에서 보고한 값이며, 이 저장소에는 데이터셋이 들어 있지 않습니다.

## 빠른 시작

```bash
git clone https://github.com/limdaihwan/edgecloud-monitoring.git
cd edgecloud-monitoring
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch
pip install -e ".[test]"
pytest -q                          # 단위 테스트
v2h-edgecloud demo                 # WAN 단절 → 정전 → 열 이상 런타임 데모
v2h-edgecloud revision --out out   # 논문 Table 9–13, Figure 4–7의 수치
```

## 대화형 테스트 대시보드

```bash
v2h-edgecloud dashboard --open      # http://127.0.0.1:8050
```

브라우저에서 이 컴퓨터의 패키지 코드를 직접 실행합니다. 외부 서버나 인터넷 연결이 필요 없습니다.

| 탭 | 내용 |
|---|---|
| Self-test | 하드 인터록, 하트비트 감독기, 서명 OTA·롤백, 정전 시 EV 예비, 하이브리드 탐지기, 거버넌스 게이트웨이를 통과/실패로 점검 |
| Fault detection | 결함 종류와 시드를 골라 30분 에피소드에 주입하고, 신호와 점수(임계값 대비), 경보 시점을 표시 |
| WAN outage | 불가용률, 평균 단절 시간, 설정값 유지 시간, 재시도 K를 바꿔 엣지, 클라우드(비관리 폴백), 클라우드(같은 로컬 규칙)를 하루 단위로 비교하고 감독기 상태를 표시 |
| Grid outage | 정전 몬테카를로: 중요 부하, EV 예비, 연결 확률별 완전 공급률 |
| Governance | 에이전트 요청 재생: Permit, Deny, Escalate와 증거 크기 |

TCN-AE 점수는 PyTorch가 설치되어 있을 때 계산됩니다. 없으면 잔차 검사만 표시합니다.

## English test dashboard

[Screenshot](docs/dashboard/preview.png) · [Interactive HTML](docs/dashboard/index.html)

Download and open the HTML in a browser to replay the CLI fault-response simulation and compare reference results. The dashboard also records the local run of the repository's pytest suite (9/9 passed).

## 논문 표·그림과 명령

| 논문 (Applied Sciences 수정본) | 명령 | 결과 파일 |
|---|---|---|
| Table 8, Figure 7a (지연, 업링크, WAN 단절 비용, 정전) | `v2h-edgecloud energy` | `results.json` |
| Table 9–12, Figure 4–6 (탐지, 오경보 168 h, McNemar, 센서 결함) | `v2h-edgecloud revision` | `rev_results.json` |
| Table 13, Figure 7a–c (정책을 맞춘 클라우드 비교, 정전 분해) | `v2h-edgecloud revision` | `fair_results.json` |
| Table 11, Figure 7b (EVT 민감도, 설정값 유지 시간) | `v2h-edgecloud extensions` | `extension_results.json` |
| 학회판 창 단위 탐지 결과 | `v2h-edgecloud faults` | `fault_results.json` |

`reference_results/`에 기준 결과가 들어 있습니다. 같은 명령을 실행하면 측정 시간(µs 단위 연산 시간)을 제외하고 같은 값이 나옵니다.

## 설치 (상세)

```bash
pip install .            # numpy, scipy (에너지·거버넌스·스케줄러)
pip install .[ml]        # + PyTorch (TCN-AE 이상 탐지)
pip install .[test] && pytest -q
```

## 명령과 논문 결과의 대응

| 명령 | 내용 | 대응 |
|---|---|---|
| `v2h-edgecloud energy` | 패킷 손실, 버스트형 WAN 단절, 1,000건 정전, 지연, 업링크 | MDPI 원고 Table 2, Figure 3 |
| `v2h-edgecloud faults` | 결함 주입 + 절제 연구 (클라우드 전용 / AD 없음 / 정적 임계값 / EVT·POT) | MDPI 원고 Table 4 |
| `v2h-edgecloud governance` | 12,000건 요청, 위반 2,400건 주입, B0–B3 비교 | Fabric 논문 Table 1–2 |
| `v2h-edgecloud scheduler` | 1,000개 시나리오, FCFS / EDF / 예비량 없음 / 클라우드 전용 / 제안 | 마이크로그리드 논문 Table 2, Fig. 3(b) |
| `v2h-edgecloud extensions` | EVT 민감도, 연속 창 수, 채널별 EVT/POT, 클라우드 설정값 유지 시간 | Applied Sciences 확장판 Table 6–8, Figure 3–4 |
| `v2h-edgecloud revision` | 168시간 오경보, 신뢰구간, McNemar, 잔차·하이브리드 탐지기, 센서 결함 분석, 정책을 맞춘 클라우드 비교, 정전 정책 분해 | Applied Sciences 수정본 Table 9–13, Figure 4–7 |
| `v2h-edgecloud demo` | WAN 단절 → 정전 → 열 이상이 이어지는 40분 런타임 데모 | 페일세이프 상태 전이 |
| `v2h-edgecloud all` | 위 실험 전체 | |

공통 옵션은 다음과 같습니다.

- `--out DIR`: 결과 JSON을 저장할 폴더
- `--quick`: 축소 실행
- `faults --retrain --epochs 50`: 동봉된 가중치를 쓰지 않고 TCN-AE를 새로 학습

## 재현성 확인 결과

**MDPI 원고**

- `energy`: 원고의 `results.json`과 모든 값이 일치합니다. 예외는 실행할 때마다 측정되는 제어 연산 시간(µs)뿐입니다.
- 비관리 충전 비용은 8.70 US$/일입니다.
- WAN 불가용률 30%에서 클라우드 전용은 4.20 US$/일로, 엣지 대비 +92%입니다.
- 정전 시 중요 부하 공급률은 엣지 97.7%, 클라우드 전용 87.5%입니다.
- `faults`: 동봉 가중치(`models/tcnae_v2h.pt`) 기준으로 `fault_results.json`과 모든 값이 일치합니다.
  - 탐지율: EVT·POT 46.7%, 정적 임계값 64.0%, AD 없음 23.0%
  - 오경보: 2.9회/일 대 18.2회/일

**Applied Sciences 수정본 (`revision`)**

- 하이브리드 탐지기(창 단위 TCN-AE EVT + 잔차 EVT): 300건 중 266건(88.7%) 탐지, 168시간 정상 데이터에서 오경보 11건(1.57회/일)
- 채널별 EVT는 25시간에서는 3.8회/일이었지만 168시간에서는 28.4회/일이라 채택하지 않았습니다.
- 같은 로컬 규칙을 폴백으로 쓴 클라우드 제어의 비용은 WAN 불가용률 30%에서 2.19 US$/일로, 엣지와 같습니다.

**Applied Sciences 확장판 (`extensions`)**

- 창 단위 EVT/POT는 위 `faults` 결과와 같고(46.7%, 2.9회/일), 채널별 EVT/POT는 88.0% 탐지, 평균 62 s, 3.8회/일입니다.
- WAN 불가용률 30%에서 설정값 유지 시간 5/15/30/60분의 클라우드 비용은 4.20/3.65/3.12/2.64 US$/일입니다.

**동반 논문 (독립 재구현)**

두 동반 논문은 원 시뮬레이터 코드가 없어서 논문에 적힌 설정으로 새로 구현했습니다. 그래서 수치가 논문과 정확히 같지 않습니다.

| 항목 | 논문 | 본 패키지 |
|---|---|---|
| 게이트웨이: 위반 거부 / 오허용 | 2,400 / 0 | 2,400 / 0 |
| 게이트웨이: 허용 / 에스컬레이션 | 8,374 / 1,226 | 8,433 / 1,167 |
| 증거 레코드 평균 크기 | 339.1 B | 339.3 B |
| 스케줄러: EDF 예비량 미만 시간 | 6.00 h | 5.61 h |
| 스케줄러: 제안 예비량 미만 시간 | 3.50 h | 3.18 h |
| 스케줄러: 제안의 w=3 완료율 | 65.2 % | 67.0 % |
| 스케줄러: J (제안 / EDF) | 0.870 / 0.868 | 0.873 / 0.867 |
| 클라우드 성공률 (p = 0.3 / 0.5 / 0.6) | 86.7 / 57.6 / 40.6 % | 86.7 / 58.0 / 40.7 % |

게이트웨이의 100% 거부율은 결정론적 규칙을 레이블이 붙은 위반에 적용한 결과입니다. 즉 규칙이 올바르게 구현되었다는 확인이지, 알려지지 않은 공격을 탐지한다는 뜻이 아닙니다.

## 모듈

| 모듈 | 역할 |
|---|---|
| `params`, `profiles` | 사례 연구 파라미터(5 kWp PV, 10 kWh ESS, 64 kWh EV, TOU)와 계절별 일 프로파일 |
| `dispatch` | 1분 규칙 기반 엣지 제어기, 기기 폴백, 안전 인터록 `clip_to_limits` |
| `network` | 2상태 마르코프 WAN 단절 과정 |
| `energy_experiments` | 에너지 실험 전체 |
| `telemetry` | 1 Hz 텔레메트리, 물리 정합 잔차 4종, 결함 주입, 하드 보호 한계 |
| `evt` | POT/GPD 임계값(식 2), 연속 3창 경보 로직 (NumPy/SciPy만 사용) |
| `detector` | TCN-AE(64/32/16, k=3, d=1/2/4, 잠재 16), 학습, ONNX 내보내기 |
| `failsafe` | NORMAL→SUSPECT→FAILSAFE→RESYNC 감독기, 서명 OTA 저장소와 롤백, 결함→조치 매핑(Table 1), `EdgeRuntime` |
| `governance` | Agent Governance Gateway(Permit/Deny/Escalate), 증거 레코드, 해시 체인 원장 |
| `scheduler` | 우선순위-예비량 탐욕 스케줄러(Algorithm 1)와 비교 기준 |

## 런타임 사용 예

```python
from v2h_edgecloud.failsafe import EdgeRuntime
from v2h_edgecloud.governance import Gateway

rt = EdgeRuntime(gateway=Gateway())
out = rt.step(m, day, load_kw, pv_kw, ess, ev, plug,
              heartbeat_ok=False, grid_ok=True, alarms=('thermal',), context=request)
# out: mode, islanded, actions, p_ess, p_ev, governance 결정
```

명령 처리 순서는 다음과 같습니다.

1. 규칙 기반 디스패치(또는 NORMAL 상태의 클라우드 설정값)
2. 결함→조치
3. V2H 방전이면 거버넌스 게이트웨이
4. 하드 인터록

에스컬레이션된 방전은 사람의 승인이 있을 때까지 실행하지 않습니다.

## 한계

- 인증된 보호 계전기와 BMS를 대체하지 않습니다. 이 소프트웨어는 그 위에서 동작하는 감독 계층입니다.
- `HashChainLedger`는 단일 운영자용 해시 체인입니다. Hyperledger Fabric의 MSP, 다자 보증, Private Data Collection은 실제 Fabric 네트워크가 있어야 하며 여기서는 측정하지 않았습니다.
- OTA 서명은 의존성을 줄이려고 HMAC-SHA256을 씁니다. 현장 배치에서는 Ed25519 같은 비대칭 서명이 필요합니다.
- INT8 양자화 지연(Jetson 18.2 ms 등)은 원고의 측정·모델 값을 파라미터로 사용합니다. 이 패키지는 ONNX 내보내기까지만 제공합니다.

## 사사

본 연구는 국토교통부/국토교통과학기술진흥원의 협력거점형 국토교통 국제협력 연구개발 사업(RS-2025-02314883)의 지원으로 수행되었음.
