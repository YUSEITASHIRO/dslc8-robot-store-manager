# DSLC8 人型ロボット店長システム（チーム kobas）

第8回対話システムライブコンペティション（DSLC8）の本選で動かした対話システムのコードです。人型ロボット Unitree G1 が携帯電話販売店の店長を演じます。音声対話・身振り・指さし・歩行を組み合わせて本社の部長を説得します。

構成の解説は Zenn の記事にあります: https://zenn.dev/tash_base/articles/dslc8-humanoid-store-manager

## 構成

| モジュール | 役割 | ファイル |
|---|---|---|
| 音声部 | 全二重の音声対話モデル（GPT-Live）で部長と話す | `src/dialogue_system/g1_live_dialogue.py` |
| 制御部 | テキストの LLM で身振り・指さし・歩行と話の進め方を決める | `src/dialogue_system/g1_live_dialogue.py`・`src/dialogue_system/g1_realtime_dialogue.py.in` |
| カメラ映像 | 部長の位置・体の向き・顔の向き・表情を推定する | `src/robot_adapter/person_attrs.py`・`user_estimator.py`・`user_estimator_service.py` |
| 内省モジュール | 応答ごとと対話全体の2種類の振り返りで改善点を作る | `src/evaluation/live_coach.py` |
| 経路計画と歩行 | 位置のずれを補正しながら目的地まで歩く | `src/robot_adapter/mjlab_adapter.py.in` |
| 監視画面 | 対話中の内部状態をブラウザに表示する | `webui/` |

## 運営の配布物の扱い

このリポジトリに運営の配布物は入っていません。配布物の行を使うファイルは末尾に `.in` を付けています。`.in` の中の `#@org` の行は配布物の行番号への参照です。

| ファイル | 参照する行数 |
|---|---|
| `src/dialogue_system/g1_realtime_dialogue.py.in` | 519 |
| `scripts/core/lib_mjlab.sh.in` | 151 |
| `configs/config.yaml.in` | 21 |
| `scripts/core/run_dialogue.sh.in` | 14 |
| `src/robot_adapter/mjlab_adapter.py.in` | 11 |

配布物を持っている場合は次のコマンドで実行できるファイルを作れます。参照する配布物のファイルと SHA-256 は `organizer_files.txt` にあります。

```bash
python scripts/fill_organizer_lines.py --init <初期配布のフォルダ> --v0826 <2026-08-26 版のフォルダ>
```

ヒューマノイドの動作制御のソフトウェアと動作データも配布物に含まれます。このリポジトリには入っていません。

運営は配布物の公開版を GitHub で公開しています: https://github.com/dslcompe/Dialogue_System_Live_Competition_8_humanoid_simulator

公開版だけでは上のコマンドを実行できません。参照する 5 ファイルのうち公開版と一致するのは `scripts/core/lib_mjlab.sh` だけです（2026-12-23 に確認）。

## 実行

実機とのやり取りには運営の PC と配布物が要ります。配布物が無い環境では動きません。

1. 上のコマンドで `.in` からファイルを作る
2. `MJLAB_REPO` に配布物（2026-11-04 版）のフォルダを設定する
3. `configs/config.yaml` を `configs/config.local.yaml` に複製して OpenAI の API キーを書く
4. 次のコマンドで環境を作って起動する（Windows と Git Bash）

```bat
run_robot.bat --setup
run_robot.bat --check <運営PCのIP>
run_robot.bat <運営PCのIP>
```

学習済みモデルの重みは起動時に配布元から取得します。監視画面は起動後に `http://localhost:8765` で開きます。

## 本選で動かした版との違い

本選（2026年11月24日）の後に加えた修正が入っています。開発用のシミュレータの起動スクリプトとテストは含みません。計算機の名前と会場の IP アドレスは仮の値に置き換えています。

評価項目の文は要旨に書き換えています。運営がチームに配った文面は含めていません。そのためプロンプトは本選で使ったものと一部異なります。

コードのコメントと画面の案内には含めていないファイルの名前が残っています。

| 名前 | 読み替え |
|---|---|
| `test.bat calib`・`lock`・`gaze`・`spots` | `python scripts/tools/calib_from_frames.py` の `auto`・`lock`・`gaze`・`spots` |
| `run_all.bat`・`run_all.sh`・`remote_cleanup.sh` | シミュレータ用の起動と終了のスクリプト（含めていません） |
| `simhost` | シミュレータや推定を動かすサーバの仮の名前 |

## ライセンス

[MIT License](LICENSE)

チーム kobas: 田代悠晟・阿部雄斗・藤原隆仁
