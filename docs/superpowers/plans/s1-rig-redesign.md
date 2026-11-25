# 新S1（3Dカメラリグ・連続コート姿勢追跡）アーキテクチャ設計・実装指示書

更新日: 2026-11-25

あなたは `tennis-analytics` リポジトリの実装ワーカー（Worker Agent）です。
現行の S1（固定ショット切り出し `video/shots.py` ＋ ピクセル合意マスク `court/calibration.py` ＋ 2Dアフィンドリフト `video/drift.py`）を根本から刷新し、**「3D物理カメラリグ（設置位置・焦点距離の大域固定）＋ 連続3軸回転トラッカー」** を実装してください。

---

## 0. 絶対厳守ルール（作業開始前に必ず読むこと）

判断に迷った場合は自己判断で仕様を変えず、必ず以下のルールに従ってください。

1. **1タスク・1コミットの徹底（TDDサイクル）**
   - 必ず **Task 1 → Task 8 の順番** で1タスクずつ実装してください。複数タスクの同時編集は禁止です。
   - 各タスクの手順：
     1. 関連する既存ファイルと既存テストを全文読む。
     2. 新規テストファイル（`tests/court/test_*.py`）を先に書き、`uv run pytest <そのテスト>` で失敗を確認する。
     3. 実装を行い、対象テストを通す。
     4. **`uv run pytest`（既存の720件＋新規テストすべてPASS）** と **`uv run ruff check src scripts tests`（エラー0件）** を確認してから英語メッセージでコミットする。

2. **言語・Git管理ルール（`AGENTS.md` 準拠）**
   - コード・識別子・docstring・コード内コメント・コミットメッセージ：**英語（English）**。
   - `STATUS.md`, `docs/` 配下：**自然な日本語**。
   - `datasets/`, `results/`, `weights/`, `*.mp4`, `*.npz`, `*.engine` は絶対に Git コミットしない。

3. **絶対に壊してはいけない既存インターフェース（Frozen Contracts）**
   - `src/tennis_analytics/court/geometry.py` の既存定数（`COURT_LENGTH_M`, `COURT_CORNERS_M` の頂点順序 near-left, near-right, far-right, far-left 等）および既存関数（`court_template`, `court_markings`, `court_keypoints`, `sample_segment`）のシグネチャと戻り値を絶対に変更しないこと。
   - `src/tennis_analytics/court/calibration.py` の `Calibration` データクラスの既存10フィールドと `__eq__`、および `evaluate_calibration` / `acceptance_verdict`（`court/evaluation.py`）を壊さないこと。
   - `observations.csv`（24列）と `players.csv`（7列）の列ヘッダを変更しないこと。
   - GPU メモリ使用量は S1 単体実行時 **ピーク 1.0 GB 以下**、S1+S2 統合実行時 **3.0 GB 以下** に抑えること。CUDA 非搭載の CI / CPU 環境でも 100% 同一ロジックが CPU フォールバックで動作すること。

4. **全モジュール共通の3次元座標系規約（符号ミス防止・厳守）**
   - **ワールド座標系（右手系、単位：メートル）**:
     - 原点 `(0, 0, 0)`：ネット中央の地面上。
     - `+X`：手前側から見て左→右（ダブルスサイドラインは `X = ±5.485 m`）。
     - `+Y`：手前ベースライン（`Y = -11.885 m`）→ ネット（`Y = 0 m`）→ 奥ベースライン（`Y = +11.885 m`）。
     - `+Z`：地面（`Z = 0 m`）から鉛直上向き。**ソフトテニスのネット上端白帯は全幅一様で `Z = +1.07 m`**（硬式テニスのような中央 `0.914 m` の垂れ下がりを作らないこと！）。
   - **カメラ座標系（OpenCV 標準ピンホール右手系）**:
     - `+x_c`：画像右方向（`u` 増加方向）。
     - `+y_c`：画像下方向（`v` 増加方向）。
     - `+z_c`：カメラ光軸の前方（被写体側。可視点は必ず `z_c > 0.2 m`）。
     - 変換式：ワールド点 `P_w = (X, Y, Z)` に対し、カメラ座標は `P_c = R @ (P_w - C)`。ここで `C = (C_x, C_y, C_z)` はワールド座標系におけるカメラ光学中心の設置位置、`R` は `det(R) == +1` の $3 \times 3$ 回転行列。
   - **符号検算用の基準テストケース（必ず Task 1 のテストに入れること）**:
     - `C = (0.0, -18.0, 4.0)`（手前ベースライン後方、高さ 4m）から原点 `(0, 0, 0)` を見下ろすカメラでは、原点で `z_c > 18.0` となり、奥ベースライン `(0, +11.885, 0)` の投影 `v` 座標は手前ベースライン `(0, -11.885, 0)` の投影 `v` 座標より**小さく（画面上方に）**なり、かつ `Z = +1.07` のネット上端は `Z = 0` のネット地面線より `v` が**小さく**なること。

---

## Task 1：3Dコート幾何拡張と3D物理カメラリグ（`geometry.py`, `rig.py`, `project.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/court/geometry.py`, `src/tennis_analytics/court/homography.py`, `src/tennis_analytics/court/project.py`, `src/tennis_analytics/court/calibration.py`, `src/tennis_analytics/court/solve.py`

### 実装仕様
1. **`src/tennis_analytics/court/geometry.py` への3D定義追加（既存コードは無変更）**
   - 定数追加：
     - `NET_HEIGHT_M = 1.07`（ソフトテニス公式ネット高・全幅一様）
     - `COURT_LINE_WIDTH_M = 0.05`（白線幅 5 cm）
     - `NET_TAPE_WIDTH_M = 0.07`（ネット白帯の見かけ厚み基準）
   - データクラス・関数追加：
     ```python
     @dataclass(frozen=True)
     class CourtLine3D:
         name: str
         p0: tuple[float, float, float]
         p1: tuple[float, float, float]
         width_m: float = COURT_LINE_WIDTH_M

     @dataclass(frozen=True)
     class CourtKeypoint3D:
         name: str
         xyz_m: tuple[float, float, float]
     ```
     - `court_markings_3d(*, include_net: bool = True) -> tuple[CourtLine3D, ...]`: 既存の `court_markings()` 9本を `z = 0.0` で変換し、`include_net=True` のときは10本目として `CourtLine3D("net_top", (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M), (HALF_WIDTH_M, 0.0, NET_HEIGHT_M), width_m=NET_TAPE_WIDTH_M)` を返す。
     - `court_keypoints_3d(*, include_net: bool = True) -> tuple[CourtKeypoint3D, ...]`: 既存14交点（`z = 0.0`）に加え、`include_net=True` なら `("net_top_left", (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M))` と `("net_top_right", (HALF_WIDTH_M, 0.0, NET_HEIGHT_M))` の計16点を返す。
     - `sample_segment_3d(p0, p1, n: int) -> np.ndarray`: 形状 `(n, 3)` を返す。

2. **`src/tennis_analytics/court/rig.py` の新設**
   - **歪みモデルの厳密整合**: 先に `homography.py` の `court_to_image` / `image_to_court` 内の `k1` の式（画像中心基準・`scale = max(height, width)` 正規化の順方向／逆方向式）を正確に読み、`Z = 0` 上で `project_points_3d` と `court_to_image(pose_to_homography(...))` が **`1e-6 px` 以内で完全一致** するように歪み関数を共有（`homography.py` の内部歪みヘルパーを呼び出す形が最善）すること！
   - データクラス定義：
     ```python
     POSE_LOCKED = "locked"
     POSE_COASTING = "coasting"
     POSE_ABSENT = "absent"

     @dataclass(frozen=True)
     class SegmentRig:
         """Segment-invariant physical camera setup (fixed tripod / standing spot)."""
         segment_id: int
         start_s: float
         end_s: float
         camera_pos_m: tuple[float, float, float]  # (Cx, Cy, Cz) in world metres
         base_focal_px: float
         k1: float = 0.0
         image_shape: tuple[int, int] = (1080, 1920)  # (height, width)

     @dataclass(frozen=True)
     class FrameCameraPose:
         """Time-varying camera orientation (3-DoF rotation + optional 1-DoF zoom)."""
         t_s: float
         segment_id: int
         rotvec_rad: tuple[float, float, float]  # Rodrigues vector in so(3)
         log_zoom: float = 0.0  # f_t = base_focal_px * exp(log_zoom)
         state: str = POSE_LOCKED
         support: float = 1.0
         reproj_error_px: float = 0.0
         inlier_lines: int = 9
         rot_cov: np.ndarray | None = None  # optional (3, 3) covariance on rotvec
     ```
   - 必須関数：
     - `rodrigues_to_matrix(rotvec) -> np.ndarray` / `matrix_to_rodrigues(R) -> np.ndarray`（`cv2.Rodrigues` ラッパーまたは数値安定な解析式）
     - `focal_at(rig: SegmentRig, pose: FrameCameraPose) -> float`: `rig.base_focal_px * math.exp(pose.log_zoom)`
     - `intrinsic_matrix(rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray`: `cx = width / 2.0`, `cy = height / 2.0`, `fx = fy = focal_at(rig, pose)` の $3 \times 3$ 行列 $K_t$。
     - `pose_to_ground_homography(rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray`:
       $H_t = K_t \begin{bmatrix} \mathbf{r}_1 & \mathbf{r}_2 & -R_t \mathbf{C} \end{bmatrix}$（$H_t[2, 2]$ で正規化、非ゼロ安全ガード付き）。
     - `project_points_3d(points_xyz: np.ndarray, rig: SegmentRig, pose: FrameCameraPose) -> tuple[np.ndarray, np.ndarray]`:
       任意の `(N, 3)` ワールド座標を画像ピクセル `(N, 2)` とカメラ奥行き `z_c` `(N,)` に投影する（`z_c <= 1e-3` のカメラ背後の点は `np.nan` にする）。
     - `pixel_to_plane_m(uv_px: np.ndarray, rig: SegmentRig, pose: FrameCameraPose, *, z_plane_m: float = 0.0) -> np.ndarray`:
       歪み除去後のカメラレイ $\mathbf{d}_w = R_t^\top K_t^{-1} \tilde{\mathbf{u}}$ と水平面 $Z = z_{\text{plane}}$ の交点 $\mathbf{C} + \frac{z_{\text{plane}} - C_z}{d_{w,z}} \mathbf{d}_w$ を計算する（地平線より上 `d_{w,z} >= -1e-5` で地面と交わらないレイは `np.nan`）。
     - `decompose_homography_to_rig(H: np.ndarray, image_shape: tuple[int, int], *, k1: float = 0.0, segment_id: int = 0, t_s: float = 0.0) -> tuple[SegmentRig, FrameCameraPose] | None`:
       候補焦点距離 $f \in \text{np.geomspace}(0.48 W, 3.2 W, 48)$ を走査し、$M = K(f)^{-1} H$（原点で $z_c > 0$ になるよう符号調整）の1列目・2列目のノルム比 $|\|\mathbf{m}_1\| / \|\mathbf{m}_2\| - 1| + |\mathbf{m}_1^\top \mathbf{m}_2| / (\|\mathbf{m}_1\|\|\mathbf{m}_2\|)$ が最小かつ物理境界（`0.7 <= Cz <= 28.0`, `4.0 <= hypot(Cx, Cy) <= 70.0`）を満たす $(f_0, R_0, \mathbf{C}_0)$ を SVD 直交化で求め、さらに4隅＋内部交点の再投影誤差が最小になるよう `scipy.optimize.least_squares`（5〜10反復の軽量最適化）で $(f_0, \mathbf{C}_0, \mathbf{r}_0)$ を磨いて返す。物理境界を満たす解が無ければ `None`。
     - `pose_to_calibration(rig: SegmentRig, pose: FrameCameraPose, *, source_frames: list[int] | None = None) -> Calibration`:
       `H = pose_to_ground_homography(rig, pose)` から既存の `Calibration` オブジェクトを生成する（`pose.state == POSE_ABSENT` のときは `CONFIDENCE_FAILED`＋単位行列、`POSE_LOCKED` / `POSE_COASTING` は `CONFIDENCE_HIGH`、14個の `keypoints` の可視状態も計算して格納）。
     - `ground_point_covariance(uv_px: tuple[float, float], pixel_std_uv: tuple[float, float], rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray`:
       中心差分で $\frac{\partial (X, Y)}{\partial (u, v)}$（$2 \times 2$）と $\frac{\partial (X, Y)}{\partial \mathbf{r}}$（$2 \times 3$）を計算し、$J_{uv} \operatorname{diag}(\sigma_u^2, \sigma_v^2) J_{uv}^\top + J_{\mathbf{r}} \Sigma_{\mathbf{r}} J_{\mathbf{r}}^\top$ の対称 $2 \times 2$ 行列を返す。

3. **`src/tennis_analytics/court/project.py` の拡張**
   - 既存の `to_court_meters` / `to_image_pixels` は一切壊さない。
   - 新関数 `estimate_stature_3d_m(foot_xy_m: tuple[float, float], top_uv_px: tuple[float, float], rig: SegmentRig, pose: FrameCameraPose) -> float | None` を追加する：
     足元 $\mathbf{P}_0 = (X, Y, 0)$、鉛直軸 $\mathbf{e}_z = (0, 0, 1)$ に対し、身長 $h \in [1.20, 2.15]$ m の頭頂点 $\mathbf{P}(h) = (X, Y, h)$ の投影 $v(h)$ が `top_uv_px[1]` に一致する $h$ を閉形式（または2回ニュートン反復）で解いて返す（範囲外なら `None`）。

### Task 1 検証コマンド
```bash
uv run pytest tests/court/test_rig.py
uv run pytest
uv run ruff check src scripts tests
```

---

## Task 2：彩度非依存の白線リッジ抽出と透視線幅1Dコリドー計測（`ridge.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/court/lines.py`, `src/tennis_analytics/court/solve_measure.py`

### 解決する問題
現行 `lines.py` は `chroma >= 30.0` の鮮やかな最大1領域しかコートと認めないため、砂オムニ・クレー・逆光で白線が消え、低アングル（`sample4-low`）でネット帯がコートを上下に分断すると奥コートの白線が全滅します。

### 実装仕様（`src/tennis_analytics/court/ridge.py` 新設）
1. **彩度非依存の2D白線テープ・リッジ検出 `white_ridge_mask(frame_bgr: np.ndarray) -> np.ndarray`**
   - BGR を `L*a*b*`（またはグレースケール輝度 `Y` ＋ 最大色差 `chroma`）に変換する。コート面の色による領域切り抜き（`court_region`）は**使わない**。
   - 画像の上端（遠方：細線）から下端（手前：太線）の複数スケールに対応するため、3段階の半幅オフセット `taus = scaled([2, 4, 8])`（`scale = max(1.0, width / 1920.0)`）について、「対象画素 `(v, u)` が上下 `±tau` の**両方**より明るく、または左右 `±tau` の**両方**より明るい」対称正コントラスト量：
     $$R_\tau(v, u) = \max\Bigl(\min(L(v, u) - L(v - \tau, u),\; L(v, u) - L(v + \tau, u)),\; \min(L(v, u) - L(v, u - \tau),\; L(v, u) - L(v, u + \tau))\Bigr)$$
     を計算し、全スケールの最大値 $R(v, u) = \max_\tau R_\tau(v, u)$ を取る（NumPy スライス演算または `cv2` シフト差分で全画面 2〜4ms で計算可能）。
   - **重要（片側ステップエッジの排除）**: `min(中央 - 左, 中央 - 右)` を取ることで、明るい空や白い横断幕のような「広い白ベタ領域や片側エッジ」はレスポンスが `0` になり、**両側を暗い背景に挟まれた細い白線テープとネット上端白帯だけ**が強く浮き出る！
   - 閾値 `R >= 14` かつ低彩度 `chroma <= 26.0` かつ最低輝度 `L >= 95` の画素を `255` とする `uint8` マスクを返す。

2. **透視線幅整合の1D法線コリドー計測 `measure_corridor_profiles(...)`**
   - 入力：`gray_frames: np.ndarray`（形状 `(B, H, W)` または単一 `(H, W)` `uint8`/`float32`）、対応する `(rig, pose)` 列、任意の除外矩形リスト `exclude_bboxes_per_frame: Sequence[Sequence[tuple[float, float, float, float]]] | None = None`、`half_window_px: int = 16`、`samples_per_line: int = 24`。
   - 各3Dマーキング `court_markings_3d(include_net=True)`（地面9本＋ネット白帯1本の計10本）について：
     1. 線分上の等間隔点 $\mathbf{P}_k$ と、線幅方向（地面線はコート面内の法線方向に `±0.5 * width_m`、ネット白帯は鉛直方向 `Z` に `±0.5 * width_m`）にずらした点を投影し、画像上の**接線単位ベクトル $\mathbf{t}_{k}$、法線単位ベクトル $\mathbf{n}_k$、および予測見かけ線幅 $w_k \in [1.2, 14.0]$ px** を求める。
     2. 画面外（マージン `half_window_px` 以内）の点、および `exclude_bboxes`（選手のBBoxを左右上下 4px 膨張させた矩形）の内部に入るサンプル点をマスク除外する。
     3. 各有効点 $\mathbf{u}_k$ の法線方向 $s \in [-R, +R]$（$2R + 1 = 33$ 点、1.0 px 刻み）の輝度プロファイル $I_k(s)$ をバイリニア補間（PyTorch が利用可能かつバッチサイズ `B >= 8` のときは `torch.nn.functional.grid_sample`、単発または CPU 時は `cv2.remap`）で一括サンプリングする。
     4. 予測線幅 $w_k$ に合わせた1Dメキシカンハット／ボックスカー差分フィルタ（中央幅 $w_k$ の平均 − 両脇幅 $w_k$ の平均）を畳み込み、最大ピーク位置 $s^*$（両隣3点の放物線補間で **0.05 px 精度のサブピクセル変位 $\delta s_k \in [-R+1, R-1]$**）とピーク強度 `snr_k` を返す。
   - 戻り値データクラス `CorridorMeasurement`：サンプル点の3D座標、線ID、予測画像座標 $\mathbf{u}_k$、法線ベクトル $\mathbf{n}_k$、サブピクセル法線残差 $\delta s_k$、信頼重み $w_k \ge 0$、および有効サンプル支持率 `support` を保持する。

### Task 2 検証コマンド
```bash
uv run pytest tests/court/test_ridge.py
uv run pytest
uv run ruff check src scripts tests
```
テスト事項：
- ネットの黒い太帯で上下に真っ二つに分断された低彩度グレー緑コート合成画像で、`white_ridge_mask` が奥ベースラインとネット上端白帯の両方を欠損なく抽出すること。
- 既知の `(rig, pose)` から回転を `0.4 deg` ずらした合成フレームに対し、`measure_corridor_profiles` のサブピクセル残差 $\delta s_k$ が真の法線ズレと `0.15 px` 以内で一致し、`exclude_bboxes` 内の白線上の白いノイズ矩形を完全に無視すること。

---

## Task 3：プラガブル初期ロック（改善版・純粋幾何イニシャライザ v2 ＋ 軽量YOLOプラグイン口）（`initializers.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/court/solve.py`, `src/tennis_analytics/court/solve_candidates.py`, `src/tennis_analytics/court/calibration.py`

### 実装仕様（`src/tennis_analytics/court/initializers.py` 新設）
1. **共通データ構造と Protocol**
   ```python
   @dataclass(frozen=True)
   class FrameProposal:
       t_s: float
       H: np.ndarray
       k1: float
       score: float
       rig_init: tuple[SegmentRig, FrameCameraPose] | None = None

   class CourtInitializer(Protocol):
       def propose(
           self, sampled_frames: Sequence[tuple[float, np.ndarray]]
       ) -> list[FrameProposal]: ...
   ```

2. **第1優先実装：`GeometricCourtInitializerV2`（学習不要・VRAM 0 MB）**
   - **Step A：動き補償つき時間メディアン背景生成 `_build_clean_court_image(frames)`**
     - 近接する最大7枚のサンプルフレームに対し、縮小グレースケール（幅 640px）上の特徴点（ORB / `goodFeaturesToTrack` + `estimateAffinePartial2D` または `findHomography`）で中央フレームへ位置合わせ（`warpPerspective`）し、画素ごとの中央値 `np.median(aligned_stack, axis=0).astype(np.uint8)` を計算する。これで動き回る選手と影が消えた「無人のコート画像」が得られる（位置合わせ不能なカット境界フレームは除外）。
   - **Step B：消失点（VP）＋ 射影複比（Cross-Ratio）格子候補生成 ＋ 既存 `fit_court` アンサンブル**
     - `white_ridge_mask(clean_bgr)` から線分を検出し共線クラスタリングする。
     - **横線群と縦線群の分離（斜めアングル許容）**：水平からの角度 `<= 35 deg` を横線候補群、`> 25 deg` を縦線候補群（重複帯は両方に所属可）とし、それぞれ2本ペアの交点投票（RANSAC）で横消失点 $VP_x$ と縦消失点 $VP_y$ を求める。
     - $VP_y$ を通る縦線候補を画面中央での横座標順に並べ、4本組 $(l_a, l_b, l_c, l_d)$ の射影複比 $\text{CR}(l_a, l_b; l_c, l_d)$ を計算する。ダブルス／シングルス／センターラインの既知X座標 `[-5.485, -4.115, 0.0, +4.115, +5.485]` から選ばれる任意の4本組の理論複比と誤差 `<= 0.06` で一致する組を候補にする（これにより**隣に別コートが並んでいても、複比と画面中央近傍度で主コートだけを正確に識別**できる！）。
     - 横線群についても `[-11.885, -6.40, +6.40, +11.885]`（3本以上の場合は複比または消失点調和比、2本の場合は `(baseline_near, baseline_far)` / `(service_near, baseline_far)` / `(baseline_near, service_far)` の代表ペア）との交点から `H` 候補を作る。
     - **合成テスト安全策**：上記候補に加え、既存の `fit_court(lines, mask)` が返した解も候補リストに合流させる（4本の外周線しかない単純な単体テスト画像でも 100% 解けるようにするため）。
   - **Step C：3D物理分解ゲート ＋ 1Dコリドースコアリング**
     - 各候補 `H` を `decompose_homography_to_rig` にかけ、物理的にあり得ないカメラ位置（地下やコートから100m先など）になる偽コート（看板や観客席の格子）を即座に棄却する！
     - 生き残った候補を Task 2 の `measure_corridor_profiles`（地面9本＋ネット白帯 $Z=1.07\text{m}$）で採点し、最良の `FrameProposal` を返す。

3. **拡張プラグイン実装：`YoloKeypointCourtInitializer`（モデルファイル存在時のみ稼働）**
   - コンストラクタ引数 `weights_path: Path = Path("weights/yolo11n-court-pose.pt")`, `imgsz: tuple[int, int] = (384, 640)`。
   - `weights_path`（または対応 `.engine`）が存在するときのみロードし、16キーポイント（信頼度 `>= 0.35` が 6点以上）から RANSAC ホモグラフィ＋PnP で `FrameProposal` を生成し、`propose()` 終了時にモデル参照を解放して `torch.cuda.empty_cache()` を呼ぶ（ピークVRAMをS2に一切残さない）。
   - ファクトリ関数 `build_initializer(mode: str = "auto", weights_path: Path | None = None)`:
     - `"geometric"` → `GeometricCourtInitializerV2()`
     - `"yolo"` → 重みが無ければ `FileNotFoundError`
     - `"auto"` → 重みが存在すれば YOLO と Geometric V2 の上位スコア採用ハイブリッド、無ければ `GeometricCourtInitializerV2()`。

### Task 3 検証コマンド
```bash
uv run pytest tests/court/test_initializers.py
uv run pytest
uv run ruff check src scripts tests
```
テスト事項：
- 隣にダミーの別コートサイドラインが2本描かれた合成画像、カメラが `18 deg` 斜めに回転した合成画像、およびカメラ高さ `Cz = 1.25 m`（超低アングル `sample4-low` 相当＋ネット白帯あり）の合成画像の3パターンすべてで、`GeometricCourtInitializerV2` がコーナー誤差 `< 3.0 px` で初期3Dリグをロックすること。
- 観客席の横縞模様だけのネガティブ画像では物理分解ゲートとコリドー支持率により候補が空（誤検出ゼロ）になること。

---

## Task 4：1Hz粗スキャン・セグメント分割・共有3Dリグ大域バンドル調整（`bundle.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/court/rig.py`, `src/tennis_analytics/court/ridge.py`, `src/tennis_analytics/court/initializers.py`

### 実装仕様（`src/tennis_analytics/court/bundle.py` 新設）
1. **1Hz 大域スキャンとハードカット／非コート区間分割 `discover_rig_segments(...)`**
   - 動画を `coarse_step_s = 1.0` 秒間隔でシーケンシャル読み出し（`iter_frames_window` 使用、シーク乱発禁止）する。
   - 隣接1秒フレーム間の縮小色ヒストグラム差分＋エッジ構造差分で「ハードカット（カメラ切替・リプレイ挿入）」を先に検知してチャンクに分ける。
   - 各チャンク内で `CourtInitializer.propose()` を走らせ、コートが見えている連続区間 `[start_s, end_s]`（3秒以上コート不在なら別セグメントまたは `absent` 区間として分離）を特定する。**カメラがパン・手ブレしていてもコートが見え続けていれば1つの連続セグメントとして維持する（旧 `shots.py` のように動きで切らない！）**。

2. **複数フレーム共有の3Dカメラリグ大域バンドル調整 `refine_segment_rig(...)`**
   - 各セグメントから、コリドー支持率が高く時刻が分散した上位最大 `M = 16` 枚のアンカーフレームを選ぶ。
   - **最適化変数ベクトル $\theta$**:
     - セグメント共有変数（5変数）：カメラ設置位置 $\mathbf{C}_{\text{seg}} = (C_x, C_y, C_z)$、基準対数焦点距離 $\log f_0$、歪み係数 $k_1$。
     - アンカーフレーム別変数（`allow_zoom=False` なら $3M$ 変数、`True` なら $4M$ 変数）：各アンカー $m$ の回転ベクトル $\mathbf{r}_m \in \mathbb{R}^3$（＋ズーム時のみ $\log z_m$、ただし $\sum_m \log z_m = 0$ 正則化つき）。
   - **目的関数（2反復のコリドー再サンプリング × `scipy.optimize.least_squares(..., loss="huber", f_scale=1.5)`）**:
     - 全 $M$ 枚のアンカーフレームにおける地面9直線＋ネット上端白帯（$Z = 1.07\text{ m}$）の1D法線サブピクセル残差 $\delta s_{m, i}$ を同時最小化する（ヤコビアン疎構造 `jac_sparsity` を指定するため、$M=16$ でも **50〜150 ms** で収束する）。
   - **効果**: 16枚のアンカーが1つのカメラ位置 $\mathbf{C}_{\text{seg}}$ と焦点距離 $f_0$ を共有するため、1枚だけでは不定になりやすい低アングルでの「カメラ高さ $C_z$ vs チルト角」がミリ・サブピクセル精度で確定する。

### Task 4 検証コマンド
```bash
uv run pytest tests/court/test_bundle.py
uv run pytest
uv run ruff check src scripts tests
```

---

## Task 5：全フレーム連続回転トラッカー＆双方向スムーザ（`trajectory.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/court/rig.py`, `src/tennis_analytics/court/ridge.py`, `src/tennis_analytics/court/bundle.py`

### 実装仕様（`src/tennis_analytics/court/trajectory.py` 新設）
1. **高速フレーム間回転オドメトリ `_estimate_interframe_rotation(...)`**
   - 隣接フレーム $(t-1, t)$ の縮小グレースケール画像（幅 `480 px`）で、除外マスク（選手BBoxがある場合はその外側）上の疎なコーナー点（最大120点、`cv2.calcOpticalFlowPyrLK`）を追跡し、既知の $K_{t-1}$ で正規化した光線ベクトル対 $(\mathbf{v}_{t-1, j}, \mathbf{v}_{t, j})$ から RANSAC Kabsch（Wahba問題、$3 \times 3$ SVD）でフレーム間の微小回転 $\Delta R_{t-1 \to t}$ とインライア信頼度を **1ms 未満** で求める。
   - これにより、ラリー中にカメラマンが素早くパンした瞬間でも次のフレームの白線予測位置が ±2px 以内に収まり、狭いコリドー探索が絶対にロストしない。

2. **バッチ1Dコリドー抽出 ＋ ブロック三重対角ガウス・ニュートン平滑化 `track_segment_rotations(...)`**
   - セグメント内のターゲット時刻列 $t_0, t_1, \dots, t_{T-1}$ について：
     1. **初期軌道生成**: Stage 1 のアンカー姿勢をオドメトリ $\Delta R_{t-1 \to t}$ で双方向積分して全フレームの初期回転 $\mathbf{r}_t^{(0)}$ を作る。
     2. **64フレーム単位のバッチプロファイル計測**: `measure_corridor_profiles` をバッチ実行し、各時刻 $t$ ごとに観測情報行列 $H_{\text{obs}, t} = \sum_i w_{t,i} \mathbf{j}_{t,i} \mathbf{j}_{t,i}^\top \in \mathbb{R}^{d \times d}$ と勾配ベクトル $\mathbf{g}_{\text{obs}, t} = \sum_i w_{t,i} \mathbf{j}_{t,i} \delta s_{t,i} \in \mathbb{R}^d$（$d=3$ またはズーム込み $d=4$、Huber 重み適用）だけを集計する（画像自体はバッチごとに即破棄するためメモリ消費は極小！）。
     3. **大域時空間連立方程式の一括求解（2〜3 Gauss-Newton 反復）**:
        観測項＋オドメトリ遷移項 $\frac{1}{\sigma_\omega^2 \Delta t}\|(\mathbf{r}_t - \mathbf{r}_{t-1}) - \delta \mathbf{r}_{\text{odom}, t}\|^2$ ＋ 角加速度ペナルティ項からなる対象正定値・ブロック三重対角行列（帯幅 $2d$）を `scipy.linalg.solve_banded`（またはブロック Thomas 法）で解く。$T = 27,000$ フレームでも **0.1秒未満** で厳密な大域最適解と各時刻の周辺共分散 $\Sigma_{\mathbf{r}, t} \in \mathbb{R}^{3 \times 3}$ が求まる！
     4. **連続状態ラベル付け（ワープ完全防止）**:
        - コリドー支持率 `support >= 0.45` かつ中央値線誤差 `<= 6.0 px` → `POSE_LOCKED`
        - 一時的な支持率低下（連続 `<= 2.0` 秒） → `POSE_COASTING`（オドメトリと前後の `LOCKED` アンカーで滑らかに補間された姿勢をそのまま出力。**絶対に単位行列や代表行列へジャンプさせない！**）
        - 連続 `> 2.0` 秒にわたり支持率 `< 0.25`（カメラが完全にコート外を向いた） → `POSE_ABSENT`

### Task 5 検証コマンド
```bash
uv run pytest tests/court/test_trajectory.py
uv run pytest
uv run ruff check src scripts tests
```
テスト事項：
- 三脚固定＋ホワイトノイズ映像で、奥ベースライン中央 `(0, +11.885, 0)` の逆射影フレーム間ジッター中央値が `< 0.015 m`（1.5 cm）になること。
- 正弦波パン＋手ブレ＋途中 0.6 秒間の全面ブラー遮蔽を含む合成動画で、全編途切れず（`absent == 0`、ワープジャンプ `0` 回）、コーナー中央値誤差 `< 2.0 px` を維持すること。

---

## Task 6：`CourtTrack` 単一キャッシュ・CLI・`shot_calibration.py` 互換ブリッジ（`track_io.py`, `track_court.py`, `shot_calibration.py`, `evaluation.py`）

### 事前確認
- 読むファイル：`src/tennis_analytics/pose/shot_calibration.py`, `src/tennis_analytics/court/evaluation.py`, `scripts/evaluate_calibration.py`, `scripts/build_shot_calibration_cache.py`, および関連テスト。

### 実装仕様
1. **`src/tennis_analytics/court/track_io.py` の新設**
   - `CourtTrack` クラス：
     - `save_court_track(track: CourtTrack, path: Path)` / `load_court_track(path: Path) -> CourtTrack`（`np.savez_compressed` 形式、JSONメタデータ文字列＋`float64`/`float32` 配列。`pickle` 不使用：`allow_pickle=False` を徹底すること！）。
     - 標準キャッシュパス関数 `court_track_cache_path(video: Path, cache_dir: Path) -> Path`: `Path(cache_dir) / f"{Path(video).stem}_court_track_v2.npz"`。
     - `track.pose_at(t_s: float) -> tuple[SegmentRig, FrameCameraPose] | None`: 二分探索で該当セグメント・時刻を引き、グリッド間は $SO(3)$ 対数・指数写像（SLERP）で滑らかに補間する。`POSE_ABSENT` またはセグメント外は `None`。
     - `track.calibration_at(t_s: float) -> Calibration | None`: `pose_to_calibration` で互換 `Calibration` を返す（セグメント外や `POSE_ABSENT` のときは `None` を返すことで、既存の `calibration_for_time` の「非コート時刻は `None`」契約と一致させる）。
     - `track.visible_intervals() -> list[Shot]`: `POSE_LOCKED` / `POSE_COASTING` が続く連続区間を `Shot(start_s, end_s, mean_motion=0.0)` のリストとして返す（下流の `shot_start_s` 互換用）。

2. **`src/tennis_analytics/pose/shot_calibration.py` への透過ブリッジ追加（既存720テスト無破壊）**
   - `calibration_for_time(video, t_s, *, cache_dir, ...)` と `shot_at(video, t_s, *, cache_dir, ...)` の先頭で：
     - `cache_dir is not None` かつ `court_track_cache_path(video, cache_dir).is_file()` の場合、メモリキャッシュ済みの `CourtTrack` から即座に `track.calibration_at(t_s)` / `track.shot_at(t_s)` を返す！
     - `.npz` が存在しない場合（既存のレガシー単体テスト実行時など）は、既存の `scan_shots` / `cached_shot_calibration` / `cached_shot_drift` パスがそのまま動く。
   - 新関数 `ensure_court_track(video: Path, cache_dir: Path, *, target_hz: float = 15.0, initializer_mode: str = "auto", allow_zoom: bool = False) -> CourtTrack` を追加する。

3. **`src/tennis_analytics/court/evaluation.py` の拡張と `scripts/track_court.py` の新設**
   - `evaluation.py` の既存関数は一切変えず、連続軌道品質を測る `evaluate_court_track(track: CourtTrack, annotations: Sequence[CornerAnnotation], *, video: str | None = None, negatives: Iterable[float] = ()) -> dict` を追加する（既存S1受入指標に加え、`locked_or_coasting_rate`, `far_baseline_jitter_median_m`, `max_corner_step_jump_px` を算出）。
   - `scripts/track_court.py` CLI を新設する：
     - 引数：`--video`, `--cache-dir`（デフォルト `results/s2/shot_calibration`）、`--output-npz`（任意）、`--hz`（デフォルト `30.0`）、`--initializer`（`auto`/`geometric`/`yolo`）、`--allow-zoom`、`--annotations`（指定時は受入評価JSONも出力）。

### Task 6 検証コマンド
```bash
uv run pytest tests/court/test_track_io.py tests/test_track_court_script.py
uv run pytest
uv run ruff check src scripts tests
```

---

## Task 7：S2 ワンパス統合・選手BBoxマスク除外・3D実身長反映（`export_observations.py`, `track/` 連携）

### 事前確認
- 読むファイル：`scripts/export_observations.py`, `src/tennis_analytics/detect/appearance.py`, `src/tennis_analytics/track/noise_model.py`, `tests/test_export_observations_script.py`

### 実装仕様
1. **`scripts/export_observations.py` の新S1対応とワンパス統合**
   - CLI引数 `--court-mode`（選択肢 `("auto", "track_v2", "one_pass", "legacy")`、デフォルト `"auto"`）を追加する：
     - `"legacy"`：従来の静止ショット＋ドリフト（単体テストの後方互換用。既存の `test_export_observations_script.py` がモックを使っている場合も壊れないよう注意すること！）。
     - `"track_v2"`：`ensure_court_track(video, cache_dir, target_hz=target_hz)` で `CourtTrack` を準備してから `iter_frames_filtered` で `LOCKED`/`COASTING` 区間のみを1パス推論する。
     - `"one_pass"`（キャッシュ未作成時の `"auto"` デフォルト）：
       1. まず Stage 1（1Hz 大域スキャン＋リグBA、30分動画で数秒）を実行してコート可視区間と `SegmentRig` を確定する。
       2. 続いて可視区間だけを `target_hz`（15Hz）で **1回だけデコード** しながら、各バッチで ① YOLO人物・姿勢検出を実行 → ② **検出された人物BBoxリストを `exclude_bboxes` として渡しつつ 1Dコリドープロファイルをその場で抽出**（白線を踏んでいる選手の足や影による白線誤認がゼロになる！） → ③ 選手の画像座標 `(contact_u, contact_v)` とBBox・HSV中央値をメモリ保持する。
       3. ストリーム終了直後にブロック三重対角ソルバ（0.1秒）で全時刻の `FrameCameraPose` を双方向確定して `*_court_track_v2.npz` を保存し、確定した厳密な `(rig, pose)` で全観測の `(x_m, y_m)` と **3D透視補正済み実身長 `height_m`（`estimate_stature_3d_m`）** を計算して `observations.csv` を書き出す！
   - **重要**: `observations.csv` の24列フォーマットは1文字も変えないこと。`height_m` に3D実身長が入ることで、S3（`track/features.py`）の身長比較から手前／奥の遠近歪みが自動的に消滅する！

### Task 7 検証コマンド
```bash
uv run pytest tests/test_export_observations_script.py
uv run pytest
uv run ruff check src scripts tests
```

---

## Task 8：実動画 4 サンプル（`sample1`〜`sample4-low`）通し検証と `STATUS.md` 更新

全単体テスト通過・`ruff` クリーンを確認した後、ローカルの `datasets/` にある全サンプル動画で実測検証を行ってください。

### 実行・確認項目
1. **新S1単体ビルド＆S1受入基準チェック**
   - `sample1`, `sample2`（4K手持ち）, `sample3-crowd`（観客・隣コート）, `sample4-low`（超低アングル長尺）のすべてで `scripts/track_court.py` を実行する。
   - 確認基準：
     - `sample1` / `sample2`：S1受入基準（成功率 `>= 0.90`、コーナー誤差中央値 `<= 10.0 px`、線再投影誤差 `<= 8.0 / 20.0 px`、ネガティブ誤検出 `0`、静止ドリフト `<= 5.0 px`）をすべて PASS し、かつワープジャンプが `0` 回であること。
     - **`sample4-low`（旧S1では校正成功 0 フレーム）**：インプレー区間のコートロックに成功し、奥ベースラインとネット白帯が重畳動画上で安定追従していること。
     - **`sample3-crowd`**：隣のコートのサイドラインに引っ張られず主コートをロックしていること。
2. **S2 ワンパス抽出 → S3 選手追跡 → 2Dコート同期描画の通し検証**
   - `export_observations.py --court-mode one_pass` の処理時間とピークVRAMを記録する。
   - `track_players.py` を実行し、`evaluate_tracking.py` で S3 受入4基準（ID入替 `<= 2.0/10min`, チーム精度 `>= 0.99`, カバレッジ `>= 0.95`, 再取得率 `>= 0.90`）の PASS と、S3選手の遠方ジッター低減を確認する。
   - `render_2d_court.py --cache-dir ...`（Task 6のブリッジ経由で自動的に新 `CourtTrack` の白線が重畳される）で確認クリップを生成し、生動画上の白線ロックと2Dコート上の選手静止安定性を確認する。
3. **`STATUS.md` と `docs/architecture.md` の更新（日本語）**
   - 新S1アーキテクチャの概要、全サンプルでの処理時間・精度・ジッター改善前後の比較数値を正直に記録する。
   - ※ 旧 `video/shots.py` と `video/drift.py` は既存テスト保護のためこのPRでは削除せず、docstring 先頭に `Deprecated by tennis_analytics.court.trajectory (S1 v2)` と明記すること。

---

## 最終完了チェックリスト（報告前に必ず全項目を確認すること）

- [ ] `uv run pytest` が全件 PASS（既存の720テスト＋新規テストすべて通過、skip/xfail の追加なし）
- [ ] `uv run ruff check src scripts tests` がエラー 0 件
- [ ] `Calibration` の互換性と `observations.csv`（24列）/ `players.csv`（7列）のヘッダが維持されている
- [ ] `.npz` 保存・読み込みで `allow_pickle=False` が守られている
- [ ] ピークVRAMが上限（単体 1GB / 統合 3GB）以内に収まり、CPUのみでもテストが全件通る
- [ ] `git status` に `results/`, `datasets/`, `weights/`, `*.mp4`, `*.npz`, `*.engine` が含まれていない
- [ ] `sample1`〜`sample4-low` の実測数値（処理時間・ロック率・コーナー誤差・S3受入指標）が `STATUS.md` に記録されている
