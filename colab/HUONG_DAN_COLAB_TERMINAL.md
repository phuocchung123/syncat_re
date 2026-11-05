# Chạy G16 + D-MPNN / Suzuki split_1 bằng Python trong terminal Colab

Hướng dẫn này dùng Git để lấy mã nguồn và dữ liệu từ repository
`https://github.com/phuocchung123/syncat_re.git`. Không cần tạo hoặc upload ZIP.
Thư mục Windows hiện tại là `syncat_re copy`; thư mục làm việc trên Colab trong
hướng dẫn là `/content/syncat_re_copy_git`.

Branch `step1_recipe` được giữ nguyên ở commit
`a1ec9cdf21569145f5a7468ebd9db4aca9f7e4f5`. Hướng dẫn này chạy trực tiếp file cũ
`src/run_approach1_grid.py`, dùng tham số `--output_dir` có sẵn để lưu log,
checkpoint và kết quả vào thư mục Google Drive đã mount. Không cần chạy thêm
script huấn luyện hoặc script sao lưu nào. Cấu hình G16 và cách chọn checkpoint
theo validation được giữ nguyên.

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

Để clone branch `colab`, branch và các commit cần dùng phải có trên GitHub.
Chạy trong terminal Windows để publish hoặc cập nhật branch khi cần:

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

Đăng nhập bằng trình duyệt:

```bash
gh auth login --hostname github.com --git-protocol https --web
```

Khi được hỏi `Authenticate Git with your GitHub credentials?`, chọn Yes. Nếu
Colab báo không có clipboard hoặc không mở được trình duyệt (`xdg-open`), mở
https://github.com/login/device bằng trình duyệt trên máy tính của bạn, nhập mã
one-time đang hiển thị trong terminal và hoàn thành cấp quyền. Giữ terminal mở
để đợi đăng nhập thành công. Nếu mã hết hạn, chạy lại lệnh đăng nhập lấy mã mới.

Sau khi terminal trở lại dấu nhắc, cấu hình Git và kiểm tra:

```bash
gh auth setup-git --hostname github.com
gh auth status
```

Không cần đưa token vào URL clone. Nếu repository truy cập công khai, bước
đăng nhập có thể bỏ qua.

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

## 6. Mount Google Drive trước khi tạo thư mục kết quả

Nếu Drive đã mount trên đúng máy Colab đang dùng, thực hiện phần kiểm tra trong
terminal bên dưới. Với một runtime mới, có thể phải mount và cấp quyền lại.

### 6.1. Mount bằng extension Colab của VS Code

1. Mở một file `.ipynb` có sẵn hoặc notebook trống trong VS Code. Chọn kernel
   thuộc **cùng server Colab** với terminal huấn luyện.
2. Nhấn Ctrl+Shift+P, chọn **Colab: Mount Google Drive to Server...**.
3. Extension thêm một ô mã vào notebook, thường có nội dung:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

4. Chỉ chạy ô mount này và hoàn thành đăng nhập/cấp quyền Google Drive. Đây là
   bước xác thực kết nối Drive; không bấm Run All notebook huấn luyện. Không
   dán hai dòng Python trên trực tiếp vào terminal Bash.
5. Khi mount hoàn tất, quay lại terminal Colab để chạy các bước còn lại.

Nếu không thấy lệnh Mount Google Drive, kiểm tra file `.ipynb` đang là tab hoạt
động và đã chọn đúng kernel Colab. Mount ở server khác sẽ không làm Drive xuất
hiện trong terminal hiện tại.

Nguồn: [hướng dẫn mount Drive của Google](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#mounting-google-drive).

### 6.2. Xác nhận Drive đã mount thật trong terminal

```bash
python -c "import os; from pathlib import Path; assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(), 'Drive chua mount: hay hoan thanh buoc 6.1 tren cung server'; print('Google Drive da san sang')"
```

Chỉ tiếp tục khi thấy `Google Drive da san sang`. Không tự tạo thư mục
`/content/drive/MyDrive` nếu kiểm tra thất bại: việc đó có thể tạo một thư mục
bình thường trên ổ đĩa tạm, không phải Drive đã kết nối.

Khi kiểm tra thành công, đường dẫn `/content/drive/MyDrive` tương ứng với
**My Drive** trong tài khoản Google Drive. Các lệnh huấn luyện bên dưới sẽ tự
tạo thư mục `SynCat_logs` tại đây.

## 7. Chạy thử đúng split_1 trong hai epoch

Chạy từ `/content/syncat_re_copy_git`:

```bash
(
set -e
cd /content/syncat_re_copy_git
python -c "import os; from pathlib import Path; assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(), 'Drive chua mount; dung lai va thuc hien buoc 6'"
python -u src/run_approach1_grid.py \
  --Data_folder /content/syncat_re_copy_git/Data/ \
  --datasets suzuki --split_ids 1 \
  --cells comb-none-rn-mlp --encoders dmpnn \
  --output_dir /content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_check \
  --epochs 2 --patience 0 --batch_size 16 \
  --emb_dim 384 --layer 2 --dropout 0.1 \
  --attention_layer 2 --num_heads 16 --reaction_combine concat \
  --lr 1e-3 --weight_decay 1e-5 --seed 42 --device 0 --num_workers 0 \
  --shuffle_train --target_scaling zscore --loss mse \
  --lr_scheduler multistep --lr_milestones 400 450 --lr_gamma 0.1 \
  --valid_ratio 0.1 --checkpoint_select best_val \
  --mc_dropout_passes 3 --clip_predictions
)
```

Hai dấu ngoặc tròn gom các lệnh thành một nhóm. `set -e` dừng nhóm nếu kiểm tra
Drive thất bại, trước khi file Python tạo thư mục đầu ra. Đây là các lệnh gõ
trực tiếp trong terminal, không cần tạo file script mới.

Hai epoch dùng để kiểm tra thực thi, không phải kết quả benchmark. Giữ nguyên
độ sâu/embedding/tập dữ liệu. Không dùng `--smoke`, vì chế độ đó dùng split_0
và giảm kích thước mô hình. Các tham số attention không tạo lớp attention cho
G16 vì cấu hình này là `none`.

Mở terminal Colab thứ hai, rồi xem log của lần kiểm tra:

```bash
tail -F /content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_check/runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/monitor/monitor.log
```

`tail -F` hiển thị các dòng log mới. Ctrl+C ở terminal xem log chỉ dừng xem log;
Ctrl+C ở terminal huấn luyện dừng chương trình huấn luyện.

Sau khi lần kiểm tra kết thúc, kiểm tra trạng thái trước khi chạy đầy đủ:

```bash
python -c "import pandas as pd; p='/content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_check/approach1_per_split.csv'; d=pd.read_csv(p); print(d[['encoder','cell','split','status','error']].to_string(index=False))"
```

Chỉ tiếp tục khi đúng một dòng G16/dmpnn/split_1 có status success. Nếu failed,
đọc error và grid.log trong thư mục kết quả của lần kiểm tra.

## 8. Chạy đầy đủ 500 epoch

Sau khi kiểm tra thành công, dùng lệnh sau với thư mục kết quả riêng:

```bash
(
set -e
cd /content/syncat_re_copy_git
python -c "import os; from pathlib import Path; assert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(), 'Drive chua mount; dung lai va thuc hien buoc 6'"
python -u src/run_approach1_grid.py \
  --Data_folder /content/syncat_re_copy_git/Data/ \
  --datasets suzuki --split_ids 1 \
  --cells comb-none-rn-mlp --encoders dmpnn \
  --output_dir /content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_full \
  --epochs 500 --patience 0 --batch_size 16 \
  --emb_dim 384 --layer 2 --dropout 0.1 \
  --attention_layer 2 --num_heads 16 --reaction_combine concat \
  --lr 1e-3 --weight_decay 1e-5 --seed 42 --device 0 --num_workers 0 \
  --shuffle_train --target_scaling zscore --loss mse \
  --lr_scheduler multistep --lr_milestones 400 450 --lr_gamma 0.1 \
  --valid_ratio 0.1 --checkpoint_select best_val \
  --mc_dropout_passes 30 --clip_predictions
)
```

- `--patience 0`: chạy đủ ngân sách epoch, vẫn lưu checkpoint tốt nhất theo validation.
- `--valid_ratio 0.1`: cấu hình tỷ lệ khi chuẩn bị dữ liệu; NPZ có sẵn không được chia lại.
- `--checkpoint_select best_val`: sau huấn luyện, nạp lại checkpoint tốt nhất để test.
- `--target_scaling zscore`: thống kê chỉ tính trên3628 mẫu train.
- `--mc_dropout_passes 30`: dự đoán trung bình qua30 lượt dropout khi đánh giá cuối.
- `--clip_predictions`: giới hạn dự đoán yield về0–1.

Log của lần đầy đủ:

```bash
tail -F /content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_full/runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/monitor/monitor.log
```

Nếu GPU hết bộ nhớ, dùng `--batch_size 8` và một output_dir mới. Batch size là
thay đổi tối ưu hóa so với cấu hình server128; không phải phép lặp y hệt.

## 9. Xác nhận kết quả đã lưu trên Google Drive

Khi terminal huấn luyện trả lại dấu nhắc, kiểm tra CSV:

```bash
python -c "import pandas as pd; p='/content/drive/MyDrive/SynCat_logs/G16_dmpnn_split1_full/approach1_per_split.csv'; d=pd.read_csv(p); print(d[['dataset','split','encoder','cell','status','best_epoch','val_loss','test_r2','test_mae','test_rmse','error']].to_string(index=False))"
```

Phải có đúng một dòng: suzuki / split_1 / dmpnn / comb-none-rn-mlp với status
success. best_epoch là chỉ số epoch từ0. MAE/RMSE dùng thang yield0–1; nhân100
để đổi sang điểm phần trăm. Test R2 không cần đổi thang. Chương trình bắt lỗi
từng thí nghiệm, vì vậy chỉ thấy tiến trình kết thúc chưa đủ để kết luận thành
công; hãy đọc cột status/error. Chi tiết lỗi nằm trong grid.log.

Trong trình duyệt Google Drive, mở **My Drive -> SynCat_logs**. Cấu trúc kết quả:

```text
My Drive/SynCat_logs/
  G16_dmpnn_split1_check/
  G16_dmpnn_split1_full/
    grid.log
    approach1_per_split.csv
    approach1_summary.csv
    runs/dmpnn/suzuki/split_1/comb-none-rn-mlp/
      model.pt
      monitor/monitor.log
      monitor/history.json
      images/
```

| File | Thời điểm tự động lưu bằng code cũ |
| --- | --- |
| `model.pt` | Khi validation loss cải thiện, giữ checkpoint tốt nhất |
| `monitor/history.json` | Sau mỗi epoch hoàn tất |
| `monitor/monitor.log`, `grid.log` | Trong quá trình chạy |
| Biểu đồ trong `images/` | Sau mỗi epoch và khi đánh giá cuối |
| `approach1_per_split.csv`, `approach1_summary.csv` | Sau khi thí nghiệm và đánh giá kết thúc |

Tất cả các file trên theo `--output_dir`, nên đổi tham số này sang Drive là đủ.
Code cũ không tự tạo `run_config.json` hoặc tên thư mục theo thời gian. Trong
khi đang train, CSV test cuối có thể chưa xuất hiện; xem history.json và log.
CSV cuối chứa cả kết quả MC+clip và các cột test_*_det cho đánh giá deterministic
không clip. Grid runner không xuất CSV dự đoán từng mẫu.

Có thể tải một bản riêng về máy bằng Download trong Google Drive hoặc thanh
Colab -> Contents. Source và dữ liệu đọc từ `/content/syncat_re_copy_git` là dữ
liệu trên runtime; chỉ phần đầu ra trong Drive đã mount được lưu trên Drive.
Việc ghi và đồng bộ Drive vẫn phụ thuộc kết nối/quota; không bảo đảm giữ được
lần ghi đang dở nếu runtime bị hủy đột ngột.

Mỗi thí nghiệm mới nên dùng output_dir mới, ví dụ đổi `_full` thành `_full_run2`
trong lệnh chạy và các lệnh xem log/CSV tương ứng. Lần chạy thành công khớp cấu
hình có thể bị bỏ qua khi dùng lại thư mục; chạy lại thí nghiệm chưa thành công
có thể xóa checkpoint cũ để bắt đầu từ đầu. Lưu checkpoint không đồng nghĩa với
resume đầy đủ: code hiện chưa khôi phục trọn vẹn optimizer/RNG khi bị ngắt.

## 10. Đồng bộ thay đổi bằng Git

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

## 11. Kết thúc phiên Colab sau khi lưu kết quả

Chờ Python chạy xong, kiểm tra status/CSV và xác nhận các file đã xuất hiện
trong Google Drive. Nếu muốn dừng sớm, nhấn Ctrl+C trong terminal huấn luyện;
chỉ các file đã ghi hoàn tất đến thời điểm đó có thể được giữ.

Trong VS Code, nhấn Ctrl+Shift+P -> Colab: Remove Server -> chọn đúng máy GPU và
xác nhận nếu được hỏi. Chỉ đóng terminal hoặc VS Code không xác nhận rằng máy
GPU đã dừng. Với runtime mới, kết nối lại và kiểm tra mount Drive trước khi
chạy thí nghiệm tiếp theo.

Nguồn:
- [Mount và quản lý server trong VS Code](https://github.com/googlecolab/colab-vscode/wiki/User-Guide).
- [Google Colab FAQ về Drive và runtime](https://research.google.com/colaboratory/faq.html).
