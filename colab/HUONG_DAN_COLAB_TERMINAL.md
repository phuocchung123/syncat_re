# Chạy G16 + D-MPNN / Suzuki split_1 bằng Python trong terminal Colab

Hướng dẫn này dùng Git để lấy mã nguồn và dữ liệu từ repository
`https://github.com/phuocchung123/syncat_re.git`. Không cần tạo hoặc upload ZIP.
Thư mục Windows hiện tại là `syncat_re copy`; thư mục làm việc trên Colab trong
hướng dẫn là `/content/syncat_re_copy_git`.

Branch `step1_recipe` được giữ nguyên ở commit
`a1ec9cdf21569145f5a7468ebd9db4aca9f7e4f5`. Branch `colab` bổ sung hướng dẫn dùng
terminal và tiện ích lưu kết quả trên Drive. Kiến trúc, dữ liệu và cách chọn
checkpoint theo validation được giữ nguyên; checkpoint/lịch sử được ghi qua
file tạm để giảm rủi ro ghi dở. Lệnh huấn luyện gốc là
`python -u src/run_approach1_grid.py ...`.

ZIP trước đây chỉ là một cách chuyển bản sao mã nguồn và dữ liệu từ máy local.
Ở repository này, cả source code lẫn train.npz/valid.npz/test.npz của split_1
đã được Git theo dõi và có trên branch nguồn ở GitHub, nên Git là đủ.

## Cấu hình của bản này

- Chỉ chạy G16: `--cells comb-none-rn-mlp`.
- Chỉ dùng D-MPNN: `--encoders dmpnn` (có chữ s, vì đây là grid runner).
- Chỉ dùng Suzuki split_1: `--datasets suzuki --split_ids 1`.
- Giữ riêng 3628 train / 404 validation / 1728 test.
- Chọn checkpoint có validation loss thấp nhất: `--checkpoint_select best_val`.
- Không thêm `--merge_valid_into_train`; cấu hình mới cần validation riêng.
- Batch size16 phù hợp để bắt đầu trên Colab; cấu hình server tham chiếu dùng128.
- 500epoch, D-MPNN depth2, embedding384, MSE trên nhãn z-score của tập train,
  Adam lr1e-3/weight_decay1e-5, MultiStepLR400/450, MC30 và clip dự đoán về0–1.

Mặc định của grid runner là G10/G6/G16 với cả GINE/D-MPNN trên nhiều split.
Phải giữ các tùy chọn phạm vi ở trên để chạy đúng một thí nghiệm.

## 1. Kết nối máy Colab có GPU

Cài extension Colab chính thức của Google và Jupyter trong VS Code. Nếu máy
Colab đã kết nối và bạn có terminal `/content#`, chuyển đến bước2.

Extension hiện cung cấp chọn máy qua kernel picker: mở một file `.ipynb`, chọn
Select Kernel -> Colab -> New Colab Server, đăng nhập và chọn GPU. Đây là thao
tác tạo kết nối; không cần bấm Run All hoặc chạy ô mã để huấn luyện.

Nguồn: https://github.com/googlecolab/colab-vscode/wiki/User-Guide

## 2. Mở terminal Colab

Nhấn Ctrl+Shift+P -> Colab: Open Terminal -> chọn cùng máy Colab. Nếu lệnh chưa
hiện, bật mục Colab Terminal trong Settings. Trong terminal này, kiểm tra GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'Chua ket noi GPU'; print('GPU:', torch.cuda.get_device_name(0))"
```

Chỉ tiếp tục khi có `CUDA: True` và tên GPU. Mã grid sẽ chọn CPU nếu CUDA không
có, vì vậy cần kiểm tra trước.

## 3. Đưa branch colab lên GitHub và clone bằng Git

Branch `colab` mới tạo hiện ở máy Windows; chưa tự động xuất hiện trên GitHub.
Nếu muốn clone đúng branch này trên Colab, trước tiên chạy trong terminal
Windows để publish branch:

```powershell
git -C "D:/workspace/syncat_folder/syncat_re copy" push -u origin colab
```

Lệnh trên được ghi để bạn chủ động thực hiện; chưa có thao tác push tự động.

Máy Colab cần đăng nhập GitHub riêng nếu repository yêu cầu quyền truy cập.
Nếu chưa có lệnh `gh`, cài GitHub CLI trong terminal Colab:

```bash
apt-get update
apt-get install -y gh
```

Đăng nhập bằng trình duyệt và cấu hình Git sử dụng phiên đăng nhập:

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git --hostname github.com
```

Làm theo mã xác thực và địa chỉ trình duyệt được terminal hiển thị. Không cần
đưa token vào URL clone. Nếu repository truy cập công khai, bước đăng nhập có
thể bỏ qua.

Sau khi branch `colab` đã được publish, chạy trong terminal Colab:

```bash
git clone --depth 1 --single-branch --branch colab \
  --filter=blob:none --sparse \
  https://github.com/phuocchung123/syncat_re.git \
  /content/syncat_re_copy_git
cd /content/syncat_re_copy_git
git sparse-checkout set src colab Data/processed/suzuki/npz/split_1
```

`--branch colab` chọn branch mới; `--depth 1` chỉ lấy lịch sử gần nhất;
`--filter=blob:none` kết hợp sparse checkout giúp lấy nội dung của các thư mục
cần chạy thay vì tải toàn bộ các tập dữ liệu/model của dự án. Các file ở cấp
gốc như README và requirements.txt vẫn được checkout.

Nếu muốn chạy ngay mà chưa publish branch mới, có thể clone branch đã có sẵn:

```bash
git clone --depth 1 --single-branch --branch step1_recipe \
  --filter=blob:none --sparse \
  https://github.com/phuocchung123/syncat_re.git \
  /content/syncat_re_copy_git
cd /content/syncat_re_copy_git
git sparse-checkout set src Data/processed/suzuki/npz/split_1
git switch -c colab
```

Chọn một trong hai cách clone ở trên. Cách thứ hai tạo branch colab local trên
máy Colab từ mã nguồn gốc đã có trên GitHub; không cần push để huấn luyện.

Nguồn:
- https://git-scm.com/docs/git-clone
- https://git-scm.com/docs/git-sparse-checkout
- https://cli.github.com/manual/gh_auth_login
- https://cli.github.com/manual/gh_auth_setup-git

## 4. Kiểm tra mã nguồn và dữ liệu đã clone

```bash
cd /content/syncat_re_copy_git
git branch --show-current
git log -1 --oneline
ls src/run_approach1_grid.py
ls Data/processed/suzuki/npz/split_1
```

`cd` chuyển thư mục làm việc. Danh sách dữ liệu phải có train.npz,
valid.npz, test.npz và split_metadata.json. Các NPZ đã có đồ thị phân tử, nên
không cần chạy bước chuẩn bị lại. Đây là file Git thông thường, không cần Git LFS.

## 5. Cài thư viện

```bash
python -m pip install "torch-geometric>=2.6,<3" rdkit numpy pandas scikit-learn scipy matplotlib tqdm
```

Giữ bản CUDA PyTorch có sẵn của Colab. requirements.txt của dự án ghim torch2.6.0;
hướng dẫn này dùng cài các thư viện cần thiết riêng để giữ môi trường Torch hiện
tại. PyG hỗ trợ batch đồ thị; RDKit hỗ trợ phân tử; pandas/scikit-learn/SciPy
dùng cho bảng dữ liệu và chỉ số; matplotlib vẽ biểu đồ. Phiên bản thư viện có
thể khác server, nên không hứa kết quả giống từng bit.

## 6. Chạy thử đúng split_1 trong hai epoch

Chạy từ `/content/syncat_re_copy_git`:

```bash
python -u src/run_approach1_grid.py \
  --Data_folder /content/syncat_re_copy_git/Data/ \
  --datasets suzuki --split_ids 1 \
  --cells comb-none-rn-mlp --encoders dmpnn \
  --output_dir /content/syncat_re_copy_results/G16_dmpnn_split1_check \
  --epochs 2 --patience 0 --batch_size 16 \
  --emb_dim 384 --layer 2 --dropout 0.1 \
  --attention_layer 2 --num_heads 16 --reaction_combine concat \
  --lr 1e-3 --weight_decay 1e-5 --seed 42 --device 0 --num_workers 0 \
  --shuffle_train --target_scaling zscore --loss mse \
  --lr_scheduler multistep --lr_milestones 400 450 --lr_gamma 0.1 \
  --valid_ratio 0.1 --checkpoint_select best_val \
  --mc_dropout_passes 3 --clip_predictions
```

Hai epoch dùng để kiểm tra thực thi, không phải kết quả benchmark. Giữ nguyên
độ sâu/embedding/tập dữ liệu. Không dùng `--smoke`, vì chế độ đó dùng split_0
và giảm kích thước mô hình. Các tham số attention không tạo lớp attention cho
G16 vì cấu hình này là `none`.

Mở terminal Colab thứ hai, rồi xem log của lần kiểm tra:

```bash
tail -F /content/syncat_re_copy_results/G16_dmpnn_split1_check/runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/monitor/monitor.log
```

`tail -F` hiển thị các dòng log mới. Ctrl+C ở terminal xem log chỉ dừng xem log;
Ctrl+C ở terminal huấn luyện dừng chương trình huấn luyện.

Sau khi lần kiểm tra kết thúc, kiểm tra trạng thái trước khi chạy đầy đủ:

```bash
python -c "import pandas as pd; p='/content/syncat_re_copy_results/G16_dmpnn_split1_check/approach1_per_split.csv'; d=pd.read_csv(p); print(d[['encoder','cell','split','status','error']].to_string(index=False))"
```

Chỉ tiếp tục khi đúng một dòng G16/dmpnn/split_1 có status success. Nếu failed,
đọc error và grid.log trong thư mục kết quả của lần kiểm tra.

## 7. Chạy đầy đủ 500 epoch

Sau khi kiểm tra thành công, dùng lệnh sau với thư mục kết quả riêng:

```bash
python -u src/run_approach1_grid.py \
  --Data_folder /content/syncat_re_copy_git/Data/ \
  --datasets suzuki --split_ids 1 \
  --cells comb-none-rn-mlp --encoders dmpnn \
  --output_dir /content/syncat_re_copy_results/G16_dmpnn_split1_full \
  --epochs 500 --patience 0 --batch_size 16 \
  --emb_dim 384 --layer 2 --dropout 0.1 \
  --attention_layer 2 --num_heads 16 --reaction_combine concat \
  --lr 1e-3 --weight_decay 1e-5 --seed 42 --device 0 --num_workers 0 \
  --shuffle_train --target_scaling zscore --loss mse \
  --lr_scheduler multistep --lr_milestones 400 450 --lr_gamma 0.1 \
  --valid_ratio 0.1 --checkpoint_select best_val \
  --mc_dropout_passes 30 --clip_predictions
```

- `--patience 0`: chạy đủ ngân sách epoch, vẫn lưu checkpoint tốt nhất theo validation.
- `--valid_ratio 0.1`: cấu hình tỷ lệ khi chuẩn bị dữ liệu; NPZ có sẵn không được chia lại.
- `--checkpoint_select best_val`: sau huấn luyện, nạp lại checkpoint tốt nhất để test.
- `--target_scaling zscore`: thống kê chỉ tính trên3628 mẫu train.
- `--mc_dropout_passes 30`: dự đoán trung bình qua30 lượt dropout khi đánh giá cuối.
- `--clip_predictions`: giới hạn dự đoán yield về0–1.

Log của lần đầy đủ:

```bash
tail -F /content/syncat_re_copy_results/G16_dmpnn_split1_full/runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/monitor/monitor.log
```

Nếu GPU hết bộ nhớ, dùng `--batch_size 8` và một output_dir mới. Batch size là
thay đổi tối ưu hóa so với cấu hình server128; không phải phép lặp y hệt.

## 8. Xác nhận kết quả và tải về

Khi terminal huấn luyện trả lại dấu nhắc, kiểm tra CSV:

```bash
python -c "import pandas as pd; p='/content/syncat_re_copy_results/G16_dmpnn_split1_full/approach1_per_split.csv'; d=pd.read_csv(p); print(d[['dataset','split','encoder','cell','status','best_epoch','val_loss','test_r2','test_mae','test_rmse','error']].to_string(index=False))"
```

Phải có đúng một dòng: suzuki / split_1 / dmpnn / comb-none-rn-mlp với status
success. best_epoch là chỉ số epoch từ0. MAE/RMSE dùng thang yield0–1; nhân100
để đổi sang điểm phần trăm. Test R2 không cần đổi thang. Chương trình bắt lỗi
từng thí nghiệm, vì vậy chỉ thấy tiến trình kết thúc chưa đủ để kết luận thành
công; hãy đọc cột status/error. Chi tiết lỗi nằm trong grid.log.

Thư mục `runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/` chứa model.pt, monitor/ và
images/. CSV tổng hợp chứa cả kết quả MC+clip và các cột test_*_det cho đánh giá
deterministic không clip. Grid runner không xuất CSV dự đoán từng mẫu.

Trong VS Code, mở thanh Colab -> Contents và tải về checkpoint, CSV hoặc các
file kết quả cần giữ bằng Download. Không bắt buộc đóng gói ZIP. Các đường dẫn
/content trong quy trình này là ổ đĩa runtime; tải kết quả về để giữ bản riêng.
Mỗi lần chạy mới nên dùng output_dir mới. Lần chạy thành công
khớp cấu hình có thể bị bỏ qua khi dùng lại thư mục; lần chạy chưa thành công
có thể bị khởi động lại từ đầu. Không có bảo đảm tiếp tục chính xác trạng thái
optimizer từ checkpoint khi runtime bị ngắt.

## 9. Đồng bộ thay đổi bằng Git

Sau khi sửa mã trên Windows, commit các file cần thiết trên branch `colab`, rồi
push branch đó lên GitHub. Trên Colab, khi không có job đang chạy, cập nhật:

```bash
cd /content/syncat_re_copy_git
git status --short
git pull --ff-only origin colab
```

Nếu có thay đổi local trên Colab, xử lý hoặc lưu chúng trước khi pull. Lệnh
pull lấy commit mới từ GitHub; các thay đổi chưa commit/push ở Windows chưa có
trên máy Colab. Đặt log/checkpoint ngoài thư mục source như các lệnh ở trên để
thư mục Git dễ giữ sạch. Sparse checkout chỉ giới hạn thư mục được tải, không
tự đồng bộ file sửa ở Windows.

## 10. Tự động lưu checkpoint và kết quả vào Google Drive đã mount

Với Drive đã được mount sẵn, có thể chạy toàn bộ bằng terminal và lưu trực tiếp
lên Drive. Git dùng để đồng bộ mã nguồn; các file kết quả được lưu vào Drive.

Sau khi cập nhật branch `colab` trên máy Colab, chạy:

```bash
cd /content/syncat_re_copy_git
python colab/run_g16_drive.py --epochs 2 --mc-passes 3
```

Nếu trước đây bạn clone bằng sparse checkout chỉ có `src` và dữ liệu, sau khi
pull bản mới hãy thêm thư mục script trước khi chạy lệnh trên:

```bash
git sparse-checkout add colab
```

Đây là lần kiểm tra hai epoch trên đúng split_1 và đúng kiến trúc G16/D-MPNN.
Lệnh đầy đủ:

```bash
python colab/run_g16_drive.py --epochs 500 --batch-size 16 --mc-passes 30
```

File này gọi lại `src/run_approach1_grid.py` với cấu hình G16/dmpnn/split_1,
validation riêng và `best_val`; không tạo một vòng huấn luyện khác. Trước khi
chạy, nó kiểm tra GPU, các NPZ và Drive thực sự đã mount tại `/content/drive`.
Nếu Drive chưa mount, nó dừng trước khi tạo thư mục kết quả, tránh ghi nhầm vào
ổ đĩa tạm dưới đường dẫn có tên giống Drive.

Mỗi lần chạy có một thư mục mới, ví dụ:

```text
My Drive/
  SynCat_runs/
    G16_dmpnn_split1_<thời điểm>_<mã riêng>/
      run_config.json
      approach1_per_split.csv
      approach1_summary.csv
      grid.log
      runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/
        model.pt
        monitor/monitor.log
        monitor/history.json
        images/
```

Terminal in ra đường dẫn thực tế của lần chạy và file monitor.log để bạn xem
tiến trình. Có thể chọn thư mục Drive khác:

```bash
python colab/run_g16_drive.py \
  --save-root /content/drive/MyDrive/MyExperiments \
  --epochs 500
```

`--save-root` phải nằm trong Drive đã mount. Tham số này cũng hỗ trợ đường dẫn
Shared Drive trong `/content/drive`. Không cần ZIP hoặc thao tác Download sau
mỗi epoch; chương trình ghi trực tiếp vào thư mục Drive đã chọn.

### Các file được tự động lưu khi nào?

| File | Thời điểm ghi |
| --- | --- |
| `model.pt` | Khi validation loss cải thiện; giữ checkpoint tốt nhất |
| `monitor/history.json` | Cuối mỗi epoch hoàn tất |
| `monitor/monitor.log` | Trong quá trình huấn luyện và đánh giá |
| Các biểu đồ trong `images/` | Sau mỗi epoch và khi đánh giá cuối |
| `approach1_per_split.csv`, `approach1_summary.csv` | Sau khi thí nghiệm và đánh giá kết thúc |
| `run_config.json` | Trước khi bắt đầu huấn luyện |

Checkpoint và lịch sử được ghi vào file tạm cùng thư mục rồi mới thay thế file
đích. Nếu ghi thất bại trước khi thay thế, file hoàn chỉnh trước đó được giữ
lại. Đây là biện pháp giảm rủi ro ghi dở; đồng bộ từ filesystem Drive lên dịch
vụ lưu trữ vẫn phụ thuộc Drive và kết nối. Nếu runtime bị hủy ngay giữa lúc ghi,
không bảo đảm giữ được thay đổi mới nhất chưa hoàn thành.

Nếu đang huấn luyện bằng lệnh cũ với output_dir trên `/content`, việc chạy lệnh
trên sẽ tạo một thí nghiệm mới; nó không chuyển thư mục đích của tiến trình đang
chạy. Chỉ dùng lệnh mới cho lần chạy tiếp theo, hoặc sao chép các file đã lưu
của lần chạy hiện tại sang Drive trước khi dừng runtime.

**Lưu checkpoint và tiếp tục huấn luyện là hai việc khác nhau.** Hiện `model.pt`
giữ model tốt nhất, cấu hình, scheduler và target scaler; chưa có đầy đủ trạng
thái Adam/RNG để tiếp tục chính xác từ epoch đang dở. Runner tạo thư mục mới để
giữ kết quả cũ; không tự resume. Các file đã ghi hoàn tất trên Drive vẫn có thể
được dùng để đánh giá/dự đoán sau khi Colab ngắt phiên. Trong khi đang train,
CSV test cuối có thể chưa tồn tại; hãy xem history.json và monitor.log.

Để chỉ xem lệnh sẽ chạy, không tạo thư mục hoặc bắt đầu training:

```bash
python colab/run_g16_drive.py --dry-run
```
