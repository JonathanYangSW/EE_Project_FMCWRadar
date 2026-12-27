%% ========================================================================
%  77 GHz 級聯毫米波 FMCW MIMO 雷達 3D 點雲解算腳本 (Final v3)
% =========================================================================
%  【功能概述】
%    讀取 TI AWR2243 四晶片級聯雷達 (12 TX x 16 RX = 192 虛擬通道) 所擷取
%    之原始複數 ADC 資料 (adc_*.mat)，執行完整 3D 點雲與徑向速度解算，並批次
%    輸出可供 Python 深度學習訓練使用之 .mat 點雲檔、3D 視覺化 .png 與 .gif。
%
%  【訊號處理管線】
%    Stage 1   : 快時間去直流 (DC Removal) 與 Hann 窗函數加權
%    Stage 2A  : 256 點 1D Range FFT (複數基頻全頻段測距，範圍 0 ~ 15.19 m)
%    Stage 2B  : 64 點慢時間 Hann 窗 + Doppler FFT (速度解析度換算)
%    Stage 2C  : 第一層頻譜域速度離群濾除 (零速 MTI 陷波 + 穩健 MAD 速度帶鎖定)
%    Stage 3   : 觀測距離區間內全距離閘掃描 (不預先以固定 dB 截斷)
%    Stage 4   : 192 虛擬通道 2D AoA 估計 (CAPON / OMP / MUSIC / BARTLETT)
%                並透過空間聚焦解算各散射點之徑向速度
%    Stage 5A  : 第二層點雲域逐點速度離群剔除 (高能參考點 MAD 統計)
%    Stage 5B  : 線性功率域 Top-P% 比例篩選 (取代固定 dB 門檻，具尺度不變性)
%    Stage 5C  : 球面座標 (R, Az, El) 轉直角座標 [X, Y, Z, Power_dB, Vel_mps]
%
%  【環境需求】
%    - MATLAB R2020a 以上 (建議 R2022a ~ R2024b；使用 tiledlayout/exportgraphics)
%    - Image Processing Toolbox (僅在 INCLUDE_SCENE_PHOTO = true 時使用 imshow)
%
%  【授權聲明】
%    本程式僅供非商業學術研究與教學使用，詳見專案根目錄 LICENSE。
% =========================================================================

clear; close all; clc;

%% ========================================================================
%  1. 使用者設定：資料路徑、AoA 演算法、輸出開關、Top-P% 與 Doppler/AoA 參數
% =========================================================================

% --- 1.1 資料夾路徑設定 (【執行前請依本機位置修改】) ---
rootFolder = fullfile('.', 'raw_data');              % 輸入母資料夾：內含 *car* 原始 ADC 子資料夾與 images/
outPngRoot = fullfile(rootFolder, 'images');         % 輸出 3D 點雲圖 (.png) 之根目錄
outMatRoot = fullfile('..', 'data', 'point_clouds'); % 輸出點雲數據 (.mat) 之根目錄 (供 Python train.py 讀取)
outGifRoot = fullfile('..', 'data', 'point_clouds_gif'); % 輸出車輛連續影格動畫 (.gif) 之資料夾

% --- 1.2 2D 到達角 (AoA) 估計演算法 ---
% 可選值：
%   'CAPON'    : 對角載入最小變異數無失真響應 (MVDR)，解析度高且旁瓣抑制佳
%   'OMP'      : 同步正交匹配追蹤 (SOMP 壓縮感知)，點雲精簡高 SNR (建議 TOP_POINT_RATIO = 0.25)
%   'MUSIC'    : 多重訊號分類法 (子空間超解析)，自動依特徵值門檻估計訊號源數 K
%   'BARTLETT' : 傳統匹配濾波波束成形，運算最快、最穩健，但主瓣較寬
AOA_METHOD = 'BARTLETT';

% --- 1.3 檔案輸出與視覺化控制開關 ---
SAVE_PNG            = true;   % 是否將每幀 3D 點雲存成 .png 至 outPngRoot
SAVE_MAT            = true;   % 是否將每幀點雲存成 .mat 至 outMatRoot (供深度學習模型使用)
SAVE_GIF            = true;   % 是否為每組所選車輛合成循環播放之 .gif 動畫
GIF_FRAME_DELAY     = 0.3;    % GIF 每幀停留時間 (秒；0.3 s 約等於 3.3 FPS)
INCLUDE_SCENE_PHOTO = true;   % 輸出 PNG/GIF 時是否右側並排顯示現場照片 (false = 純 3D 點雲，免 Image Processing Toolbox)
EXPORT_5D_VELOCITY  = false;  % false: storedata/points 維持 (N,4) [X,Y,Z,Power_dB] 相容現有 train.py
                              % true : storedata/points 升級為 (N,5) 附加徑向速度 Velocity_mps
                              % (不論 true/false，.mat 內皆會額外保存 points_5d 與 velocity 欄位)

% --- 1.4 線性功率域 Top-P% 比例篩選設定 (取代固定相對 dB 門檻) ---
% 全距離閘掃描後依線性功率排序，僅保留最強前 P% 之高信賴散射點：
%   - CAPON / MUSIC / BARTLETT：建議設 0.10 (保留前 10%，每幀約 120 ~ 300 點)
%   - OMP (SOMP)              ：因殘差收斂會提早終止、候選點較少，建議調高至 0.15 ~ 0.25
TOP_POINT_RATIO = 0.10;

% --- 1.5 Doppler FFT 與雙階段 MAD 速度離群點剔除參數 ---
doppCfg.enableMtiNotch     = true;   % 是否啟用零都卜勒 MTI 陷波濾除靜態背景 (量測「靜止車輛」時請改 false)
doppCfg.mtiNotchHalfWidth  = 2;      % 零速濾除半寬 (bins)：2 表示濾除 Doppler bin [-2, +2] (第 31~35 格)
doppCfg.rdTopRatioForEst   = 0.03;   % 取 Range-Doppler 能量圖前 3% 強單元估計主目標速度中心
doppCfg.doppOutlierSigma   = 2.5;    % [第一層-頻譜域] MAD 速度帶保留倍數 (越小越嚴格)
doppCfg.minDoppSpreadBins  = 3.0;    % 速度分佈展寬下限 (bins)，避免剛體車身速度帶被過度收窄
doppCfg.minKeepDoppBins    = 12;     % 至少保留的 Doppler 快照數 (確保 Capon/MUSIC 共變異數矩陣滿秩穩定)
doppCfg.velRefTopRatio     = 0.25;   % [第二層-點雲域] 取前 25% 高能候選點計算穩健速度中位數與 MAD
doppCfg.pointOutlierSigma  = 2.5;    % [第二層-點雲域] 逐點速度離群剔除門檻 (MAD 倍數)
doppCfg.minPointSpreadBins = 2.0;    % 逐點速度 MAD 下限 (bins)
doppCfg.tdmChirpPeriod_s   = 720e-6; % 12-TX TDM 有效 Chirp 週期 (秒；僅用於換算 m/s，不影響離群判定)

% --- 1.6 2D AoA 演算法核心參數 ---
aoaCfg.Npick           = 16;     % 單一距離閘最多擷取之 2D 角度峰值數
aoaCfg.minAzSep        = 2;      % 峰值間最小方位角分離度 (度)，抑制相鄰旁瓣重複取點
aoaCfg.minElSep        = 3;      % 峰值間最小仰角分離度 (度)
aoaCfg.caponDiagLoad   = 0.08;   % [CAPON] 對角載入比例係數 (增強少快照共變異數矩陣之數值穩定性)
aoaCfg.ompMinDropRatio = 0.015;  % [OMP]   單次迭代殘差能量最小下降比例，低於此值即提早收斂
aoaCfg.musicEigRatio   = 0.08;   % [MUSIC] 特徵值能量比門檻 (相對於最大特徵值)，自動決定訊號子空間維度 K
aoaCfg.musicMaxSources = 8;      % [MUSIC] 訊號子空間最大維度上限 K_max

%% ========================================================================
%  2. 互動式掃描與選擇車輛資料夾 (支援單選、複選或全部批次處理)
% =========================================================================
allItems   = dir(fullfile(rootFolder, '*car*'));
subFolders = allItems([allItems.isdir] & ~ismember({allItems.name}, {'.', '..'}));

if isempty(subFolders)
    error('在 %s 中找不到任何名稱包含 car 的資料夾！請確認 rootFolder 路徑設定。', rootFolder);
end

[~, fOrd]  = sort({subFolders.name});
subFolders = subFolders(fOrd);

fprintf('\n======================================================\n');
fprintf('目前選用 AoA 演算法：%s | Top 比例：%.1f%% | MTI：%d\n', ...
        upper(AOA_METHOD), TOP_POINT_RATIO * 100, doppCfg.enableMtiNotch);
fprintf('偵測到以下可用的車輛量測資料夾：\n');
fprintf('  [ 0] 全部車輛資料夾一次處理 (%d 組)\n', numel(subFolders));
for idx = 1:numel(subFolders)
    fprintf('  [%2d] %s\n', idx, subFolders(idx).name);
end
fprintf('======================================================\n');

choice = input(sprintf('請輸入要處理的編號 (單選輸入如 1，複選輸入如 [1 3]，全部輸入 0，預設 1): '));
if isempty(choice)
    choice = 1;
end

if isscalar(choice) && choice == 0
    selectedIndices = 1:numel(subFolders);
else
    if ~isnumeric(choice) || any(choice < 1) || any(choice > numel(subFolders)) || any(mod(choice, 1) ~= 0)
        error('輸入無效，請輸入 0 或 1~%d 之間的整數（複選請用中括號如 [1 2]）。', numel(subFolders));
    end
    selectedIndices = unique(choice, 'stable');
end

selectedFolders = {subFolders(selectedIndices).name};
fprintf('--> 已選擇處理 %d 組資料夾：%s\n\n', numel(selectedFolders), strjoin(selectedFolders, ', '));

% 現場照片預設存放於 rootFolder/images/
imgFolder = fullfile(rootFolder, 'images');

%% ========================================================================
%  3. 預先計算雷達物理參數、窗函數與 192 通道 2D 導向向量字典
% =========================================================================

% --- 3.1 物理觀測距離與角度搜尋網格 ---
% Stage 3 將對 [RANGE_MIN_M, RANGE_MAX_M] 內所有距離閘逐一進行 2D AoA 解算
% 若需掃描全距離 0 ~ 15.19 m (256 bins)，可改設 RANGE_MIN_M = 0; RANGE_MAX_M = inf;
RANGE_MIN_M = 4.0;          % 最小觀測距離 (公尺，避開近場天線耦合雜波)
RANGE_MAX_M = 15.0;         % 最大觀測距離 (公尺)
azGrid      = -75:1:75;     % 方位角搜尋網格 (度)，步進 1° (共 151 點)
elGrid      = -10:1:10;     % 仰角搜尋網格 (度)，步進 1° (共 21 點)

% --- 3.2 TI AWR2243 Cascade FMCW 波形與測距參數 ---
c             = 3e8;          % 光速 (m/s)
fc            = 78.26378e9;   % 中心載波頻率 (Hz)
lambda        = c / fc;       % 波長 (m)
numADCSample  = 256;          % 單一 Chirp 快時間 ADC 取樣點數
numChirps     = 64;           % 單幀慢時間 Chirp 數
adcSampleRate = 8e6;          % ADC 取樣率 (Hz)
chirpSlope    = 78.986e12;    % 調頻斜率 S (Hz/s)
rangeFFTSize  = 256;          % Range FFT 點數 (複數基頻完整保留 256 bins)

chirpRampTime   = numADCSample / adcSampleRate;                % 有效取樣時間 T_c (s)
chirpBandwidth  = chirpSlope * chirpRampTime;                  % 有效調頻頻寬 B (Hz)
rangeResolution = c / (2 * chirpBandwidth);                    % 理論距離解析度 dR (m)
rangeBinSize    = rangeResolution * numADCSample / rangeFFTSize; % 單一距離閘寬度 (m)

Npos              = rangeFFTSize;
rangeAxis         = (0:Npos-1).' * rangeBinSize;               % 距離軸 (0 ~ 15.19 m)
rangeCompensation = (max(rangeAxis, 1.0)).^2.5;                % 距離衰減補償權重 (補償遠距目標路徑損耗)

% --- 3.3 快時間與慢時間 Hann 窗函數 ---
n      = (0:numADCSample-1).';
wRange = reshape(0.5 - 0.5*cos(2*pi*n/(numADCSample-1)), [numADCSample 1 1 1]);

m           = (0:numChirps-1);
wDopp       = reshape(0.5 - 0.5*cos(2*pi*m/(numChirps-1)), [1 numChirps 1 1]);
doppBinAxis = (-numChirps/2 : numChirps/2 - 1).';              % Doppler 索引 [-32, ..., 0, ..., 31] (第 33 格為零速)
velRes      = lambda / (2 * numChirps * doppCfg.tdmChirpPeriod_s); % 單一 Doppler bin 對應速度解析度 (m/s)

% --- 3.4 建立 TI Cascade 192 虛擬天線陣列座標 (12 TX x 16 RX) ---
% 單位為設計半波長 (lambda_design / 2, f_design = 76.8 GHz)
TI_Cascade_TX_position_azi = [11 10 9 32 28 24 20 16 12 8 4 0];
TI_Cascade_TX_position_ele = [ 6  4 1  0  0  0  0  0  0 0 0 0];
TI_Cascade_RX_position_azi = [11:14 50:53 46:49 0:3];
TI_Cascade_RX_position_ele = zeros(1, 16);

% 依實測 TDM 發射與四晶片接收通道重排順序對齊陣列幾何
TxToEnable       = 12:-1:1;
RxForMIMOProcess = [13 14 15 16 1 2 3 4 9 10 11 12 5 6 7 8];

D_TX     = TI_Cascade_TX_position_azi(TxToEnable);
D_TX_ele = TI_Cascade_TX_position_ele(TxToEnable);
D_RX     = TI_Cascade_RX_position_azi(RxForMIMOProcess);
D_RX_ele = TI_Cascade_RX_position_ele(RxForMIMOProcess);

% 合成 192 個虛擬陣元位置 [水平座標, 垂直座標] (排序：irx 先變、itx 後變)
D192 = zeros(192, 2);
idx  = 0;
for itx = 1:12
    for irx = 1:16
        idx = idx + 1;
        D192(idx, 1) = D_TX(itx) + D_RX(irx);
        D192(idx, 2) = D_TX_ele(itx) + D_RX_ele(irx);
    end
end

% --- 3.5 建立 2D 空間導向向量字典 A (192 x Ngrid) ---
% d 為實際載頻對應之歸一化陣元間距 (0.5 * fc / 76.8 GHz)
% 水平項採負號以修正虛擬陣列與光學相機視角之左右鏡像翻轉
d        = 0.5 * 78.26378 / 76.8;
[AZ, EL] = meshgrid(azGrid, elGrid);
azList   = AZ(:).';
elList   = EL(:).';
Ngrid    = numel(azList);

A = zeros(192, Ngrid);
for ig = 1:Ngrid
    phase   = -D192(:,1)*sind(azList(ig))*cosd(elList(ig)) + D192(:,2)*sind(elList(ig));
    A(:,ig) = exp(1j*2*pi*d*phase);
end
A_norm = A / sqrt(size(A, 1)); % 單位範數導向向量字典 (供 OMP / MUSIC 投影計算使用)

% --- 3.6 打包固定雷達參數結構體 (傳入子函式避免重複計算) ---
radarPrm.RANGE_MIN_M       = RANGE_MIN_M;
radarPrm.RANGE_MAX_M       = RANGE_MAX_M;
radarPrm.TOP_POINT_RATIO   = TOP_POINT_RATIO;
radarPrm.rangeFFTSize      = rangeFFTSize;
radarPrm.numChirps         = numChirps;
radarPrm.Npos              = Npos;
radarPrm.rangeAxis         = rangeAxis;
radarPrm.rangeCompensation = rangeCompensation;
radarPrm.wRange            = wRange;
radarPrm.wDopp             = wDopp;
radarPrm.doppBinAxis       = doppBinAxis;
radarPrm.velRes            = velRes;
radarPrm.azList            = azList;
radarPrm.elList            = elList;
radarPrm.A                 = A;
radarPrm.A_norm            = A_norm;

%% ========================================================================
%  4. 批次處理各車輛資料夾，輸出點雲 (.mat)、視覺化 (.png) 與動畫 (.gif)
% =========================================================================
methodTag  = upper(AOA_METHOD);
ratioTag   = sprintf('TOP%02d', round(TOP_POINT_RATIO * 100));
fullTag    = sprintf('%s_DOPP_%s', methodTag, ratioTag);
totalFiles = 0;

for sIdx = 1:numel(selectedFolders)
    targetFolder = selectedFolders{sIdx};
    matFolder    = fullfile(rootFolder, targetFolder);

    % 由資料夾名稱擷取車輛編號 (例如 20250827_car01 -> car01)
    tokens = regexp(targetFolder, '(car\d+)', 'tokens');
    if isempty(tokens)
        warning('資料夾名稱無法辨識 carXX，略過：%s', targetFolder);
        continue;
    end
    carTag = tokens{1}{1};

    % 建立對應之輸出子資料夾
    carPngOutDir = fullfile(outPngRoot, [carTag, '_', fullTag]);
    carMatOutDir = fullfile(outMatRoot, carTag);
    if SAVE_PNG && ~exist(carPngOutDir, 'dir'), mkdir(carPngOutDir); end
    if SAVE_MAT && ~exist(carMatOutDir, 'dir'), mkdir(carMatOutDir); end
    if SAVE_GIF && ~exist(outGifRoot, 'dir'),   mkdir(outGifRoot);   end

    framesData = struct('pc', {}, 'imgPath', {}, 'imgName', {}, 'matName', {});

    % 搜尋並排序所有 adc_*.mat 原始雷達幀
    matFiles = dir(fullfile(matFolder, 'adc_*.mat'));
    if isempty(matFiles)
        warning('資料夾內找不到 adc_*.mat，略過：%s', matFolder);
        continue;
    end
    [~, sortIdx] = sort({matFiles.name});
    matFiles     = matFiles(sortIdx);

    fprintf('======================================================\n');
    fprintf('[資料夾 %d/%d] 開始處理 %s (共 %d 檔 | %s)\n', ...
            sIdx, numel(selectedFolders), targetFolder, numel(matFiles), fullTag);

    for fIdx = 1:numel(matFiles)
        matName     = matFiles(fIdx).name;
        matFullPath = fullfile(matFolder, matName);

        numMatch = regexp(matName, 'adc_(\d+)', 'tokens');
        if isempty(numMatch)
            continue;
        end
        frameNumStr = numMatch{1}{1};
        frameNum    = str2double(frameNumStr);

        % 載入並驗證原始 ADC 4D 張量維度 [256 x 64 x 16 x 12]
        S = load(matFullPath, 'adcData');
        if ~isfield(S, 'adcData') || ~isequal(size(S.adcData), [256 64 16 12])
            warning('  略過異常檔案 (缺少 adcData 或維度非 [256 64 16 12])：%s', matName);
            continue;
        end

        % 執行完整單幀訊號處理 -> 5D 點雲 [X, Y, Z, Power_dB, Velocity_mps]
        tStart = tic;
        [pc, procInfo] = process_adc_to_pointcloud(S.adcData, radarPrm, AOA_METHOD, aoaCfg, doppCfg);
        tCost  = toc(tStart);

        % 自動尋找對應之現場照片 (用於視覺化與寫入 meta.img_name)
        [imgPath, imgName] = find_scene_photo(imgFolder, carTag, frameNum, frameNumStr);

        % --- 輸出 1：儲存點雲數據 (.mat, v7 格式以利 Python scipy.io 讀取) ---
        if SAVE_MAT
            points_5d = single(pc);
            velocity  = single(pc(:, 5));
            if EXPORT_5D_VELOCITY
                storedata = points_5d;        % (N, 5): [X, Y, Z, Power_dB, Velocity_mps]
            else
                storedata = points_5d(:, 1:4); % (N, 4): [X, Y, Z, Power_dB]，相容現有 Python 訓練腳本
            end
            points = storedata;

            % 紀錄處理中繼資料 (供 Python 資料配對與審計分析使用)
            meta = struct();
            meta.car_tag          = carTag;
            meta.frame_num        = int32(frameNum);
            meta.mat_name         = matName;
            meta.img_name         = imgName;
            meta.aoa_method       = methodTag;
            meta.top_point_ratio  = TOP_POINT_RATIO;
            meta.n_range_bins     = int32(procInfo.nRangeBins);
            meta.n_inlier_dopp    = int32(procInfo.nInlierDopp);
            meta.med_dopp_bin     = procInfo.medDoppBin;
            meta.n_raw_points     = int32(procInfo.nRawPoints);
            meta.n_vel_inlier_pts = int32(procInfo.nVelInlierPts);

            outMatPath = fullfile(carMatOutDir, sprintf('%s_%s.mat', carTag, frameNumStr));
            save(outMatPath, 'storedata', 'points', 'points_5d', 'velocity', 'meta', '-v7');
        end

        % --- 輸出 2：背景繪製並儲存 3D 點雲圖 (.png) ---
        if SAVE_PNG
            outPngPath = fullfile(carPngOutDir, sprintf('%s_%s_%s.png', carTag, frameNumStr, fullTag));
            save_pointcloud_png(pc, outPngPath, fullTag, carTag, matName, imgPath, imgName, ...
                                RANGE_MAX_M, rangeAxis, INCLUDE_SCENE_PHOTO);
        end

        % --- 快取影格資訊供最後合成單車 GIF 動畫 ---
        if SAVE_GIF
            gIdx = numel(framesData) + 1;
            framesData(gIdx).pc      = pc;
            framesData(gIdx).imgPath = imgPath;
            framesData(gIdx).imgName = imgName;
            framesData(gIdx).matName = matName;
        end

        totalFiles = totalFiles + 1;
        fprintf('  (%3d/%3d) %s -> RangeBins:%3d | Dopp:%2d/64 (中位Bin:%+5.1f) | 點數:%4d/%4d | %.2fs\n', ...
                fIdx, numel(matFiles), matName, procInfo.nRangeBins, procInfo.nInlierDopp, ...
                procInfo.medDoppBin, size(pc, 1), procInfo.nVelInlierPts, tCost);
    end

    % --- 輸出 3：將整組車輛影格合成 .gif 動畫 ---
    if SAVE_GIF && ~isempty(framesData)
        outGifPath = fullfile(outGifRoot, sprintf('%s_%s.gif', carTag, fullTag));
        fprintf('  --> 正在合成 GIF 動畫 (%d 幀)：%s ...\n', numel(framesData), outGifPath);
        save_car_gif(framesData, outGifPath, fullTag, carTag, ...
            RANGE_MAX_M, rangeAxis, INCLUDE_SCENE_PHOTO, GIF_FRAME_DELAY);
    end
end

fprintf('\n======================================================\n');
fprintf('全部處理完成！共處理 %d 個檔案 (%s)\n', totalFiles, fullTag);
if SAVE_PNG, fprintf('  點雲圖 (.png) 輸出位置：%s\n', outPngRoot); end
if SAVE_MAT, fprintf('  點雲檔 (.mat) 輸出位置：%s\n', outMatRoot); end
if SAVE_GIF, fprintf('  點雲動畫 (.gif) 輸出位置：%s\n', outGifRoot); end
fprintf('======================================================\n');

%% ========================================================================
%  局部副程式 1：單幀雷達訊號處理 (Range/Doppler FFT + 雙層 MAD + 2D AoA + Top-P%)
% =========================================================================
%  輸入：
%    adcData   - [256 x 64 x 16 x 12] 原始複數 ADC 張量 (Samples x Chirps x RX x TX)
%    prm       - 第 3 節預計算之雷達參數與導向向量字典結構體
%    aoaMethod - 角度估計方法字串 ('CAPON' | 'OMP' | 'MUSIC' | 'BARTLETT')
%    aoaCfg    - AoA 演算法參數結構體
%    doppCfg   - Doppler MTI 與雙階段 MAD 參數結構體
%  輸出：
%    pc        - (N x 5) 矩陣，欄位依序為 [X(m), Y(m), Z(m), Power_dB, Velocity(m/s)]
%    info      - 處理過程統計資訊 (距離閘數、保留 Doppler 數、中位速度、篩選前後點數)
% =========================================================================
function [pc, info] = process_adc_to_pointcloud(adcData, prm, aoaMethod, aoaCfg, doppCfg)
    info = struct('nRangeBins', 0, 'nInlierDopp', 0, 'medDoppBin', 0, ...
                  'nRawPoints', 0, 'nVelInlierPts', 0);

    % --- Stage 1 & 2A：快時間去直流、加 Hann 窗與 256 點 1D Range FFT ---
    x      = adcData - mean(adcData, 1);
    x      = x .* prm.wRange;
    Xrange = fft(x, prm.rangeFFTSize, 1); % [256 x 64 x 16 x 12]

    % --- Stage 2B：慢時間加 Hann 窗與 64 點 Doppler FFT (零頻移至中心第 33 格) ---
    Xdopp = fftshift(fft(Xrange .* prm.wDopp, prm.numChirps, 2), 2); % [256 x 64 x 16 x 12]

    % --- Stage 3：鎖定觀測距離區間內「全部」距離閘 (不做預先 dB 截斷) ---
    rangeMask       = (prm.rangeAxis >= prm.RANGE_MIN_M) & (prm.rangeAxis <= prm.RANGE_MAX_M);
    candidateBins   = find(rangeMask);
    info.nRangeBins = numel(candidateBins);
    if isempty(candidateBins)
        pc = zeros(0, 5);
        return;
    end

    % --- Stage 2C：第一層頻譜域速度離群點濾除 (MTI 陷波 + 穩健 MAD 速度帶鎖定) ---
    % 1) 計算所有虛擬通道加總之 Range-Doppler 能量圖並補償距離衰減
    rdPower = sum(sum(abs(Xdopp).^2, 3), 4); % [256 x 64]
    rdPower = reshape(rdPower(1:prm.Npos, :), prm.Npos, prm.numChirps) .* prm.rangeCompensation;

    % 2) 建立允許之 Doppler 通道遮罩 (可選濾除零速附近之靜態建築／地面雜波)
    validDoppMask = true(1, prm.numChirps);
    if doppCfg.enableMtiNotch
        validDoppMask(abs(prm.doppBinAxis) <= doppCfg.mtiNotchHalfWidth) = false;
    end
    if ~any(validDoppMask)
        validDoppMask = true(1, prm.numChirps);
    end
    validDoppIdx  = find(validDoppMask);
    validDoppBins = prm.doppBinAxis(validDoppIdx);

    % 3) 取候選距離區間內前 rdTopRatioForEst 強能單元，估計主目標運動速度分佈
    rdSub           = rdPower(candidateBins, validDoppIdx);
    rdVec           = rdSub(:);
    [~, rdOrd]      = sort(rdVec, 'descend');
    nEstCells       = max(1, min(numel(rdVec), round(numel(rdVec) * doppCfg.rdTopRatioForEst)));
    topLinear       = rdOrd(1:nEstCells);
    [~, topDoppCol] = ind2sub(size(rdSub), topLinear);
    topDoppVals     = validDoppBins(topDoppCol);

    % 4) 透過中位數與 MAD (1.4826 * median(|v - med|)) 鎖定主速度帶，剔除異常速度雜訊
    medDopp       = median(topDoppVals);
    madDopp       = 1.4826 * median(abs(topDoppVals - medDopp));
    effSpread     = max(madDopp, doppCfg.minDoppSpreadBins);
    inlierLocal   = abs(validDoppBins - medDopp) <= (doppCfg.doppOutlierSigma * effSpread);
    inlierDoppIdx = validDoppIdx(inlierLocal);

    % 5) 保底機制：確保快照數 >= minKeepDoppBins，避免 Capon/MUSIC 共變異數矩陣病態
    minKeep = min(doppCfg.minKeepDoppBins, numel(validDoppIdx));
    if numel(inlierDoppIdx) < minKeep
        [~, nearOrd]  = sort(abs(validDoppBins - medDopp), 'ascend');
        inlierDoppIdx = sort(validDoppIdx(nearOrd(1:minKeep)));
    end

    inlierDoppBins   = prm.doppBinAxis(inlierDoppIdx);
    nInlierDopp      = numel(inlierDoppIdx);
    info.nInlierDopp = nInlierDopp;
    info.medDoppBin  = medDopp;

    % 6) 擷取內點 Doppler 子張量，並重新計算各距離閘能量權重
    Xdopp_inlier = Xdopp(:, inlierDoppIdx, :, :); % [256 x nInlierDopp x 16 x 12]
    rangePower   = sum(sum(mean(abs(Xdopp_inlier).^2, 2), 3), 4);
    rangePower   = reshape(rangePower(1:prm.Npos), [], 1) .* prm.rangeCompensation;

    % --- Stage 4：對每個候選距離閘執行 192 通道 2D AoA 估計與逐點速度解算 ---
    maxPts     = numel(candidateBins) * aoaCfg.Npick;
    pointRange = zeros(maxPts, 1);
    pointAz    = zeros(maxPts, 1);
    pointEl    = zeros(maxPts, 1);
    pointPower = zeros(maxPts, 1);
    pointDopp  = zeros(maxPts, 1);
    ptCount    = 0;

    for ib = 1:numel(candidateBins)
        k = candidateBins(ib);

        % 重排為空間快照矩陣 Z [nInlierDopp x 192] (通道順序與 D192 完全一致：irx 先變、itx 後變)
        tmp = permute(Xdopp_inlier(k, :, 1:16, 1:12), [2, 3, 4, 1]); % [nInlierDopp x 16 x 12]
        Z   = reshape(tmp, nInlierDopp, 192);

        [peakIdx, peakPower] = estimate_aoa_2d( ...
            Z, prm.A, prm.A_norm, prm.azList, prm.elList, aoaMethod, aoaCfg);

        nP = numel(peakIdx);
        if nP > 0
            % 對每個偵測到的角度峰值進行空間聚焦，取出能量最強之 Doppler 通道作為該點速度
            doppSpec         = abs(Z * conj(prm.A(:, peakIdx))).^2; % [nInlierDopp x nP]
            [~, bestDoppRow] = max(doppSpec, [], 1);
            peakDoppBins     = inlierDoppBins(bestDoppRow);

            idxRange             = (ptCount + 1):(ptCount + nP);
            pointRange(idxRange) = prm.rangeAxis(k);
            pointAz(idxRange)    = prm.azList(peakIdx).';
            pointEl(idxRange)    = prm.elList(peakIdx).';
            pointPower(idxRange) = rangePower(k) * peakPower(:);
            pointDopp(idxRange)  = peakDoppBins(:);
            ptCount              = ptCount + nP;
        end
    end

    if ptCount == 0
        pc = zeros(0, 5);
        return;
    end

    pointRange      = pointRange(1:ptCount);
    pointAz         = pointAz(1:ptCount);
    pointEl         = pointEl(1:ptCount);
    pointPower      = pointPower(1:ptCount);
    pointDopp       = pointDopp(1:ptCount);
    info.nRawPoints = ptCount;

    % --- Stage 5A：第二層點雲域速度離群點剔除 (穩健 MAD 統計) ---
    % 以最強前 velRefTopRatio 候選點建立參考速度分佈，避免空距離閘雜訊拉偏中位數
    [~, pOrdAll] = sort(pointPower, 'descend');
    nRef         = max(1, min(ptCount, round(ptCount * doppCfg.velRefTopRatio)));
    refDopp      = pointDopp(pOrdAll(1:nRef));

    ptMedDopp   = median(refDopp);
    ptMadDopp   = 1.4826 * median(abs(refDopp - ptMedDopp));
    ptEffSpread = max(ptMadDopp, doppCfg.minPointSpreadBins);

    velKeep = abs(pointDopp - ptMedDopp) <= (doppCfg.pointOutlierSigma * ptEffSpread);
    if ~any(velKeep)
        velKeep = true(ptCount, 1); % 防呆保護：避免極端情境全數濾空
    end

    pointRange         = pointRange(velKeep);
    pointAz            = pointAz(velKeep);
    pointEl            = pointEl(velKeep);
    pointPower         = pointPower(velKeep);
    pointDopp          = pointDopp(velKeep);
    nSurvive           = numel(pointPower);
    info.nVelInlierPts = nSurvive;

    % --- Stage 5B：線性功率域 Top-P% 比例篩選 (具尺度不變性，根除強鏡面遮蔽效應) ---
    [~, pOrd] = sort(pointPower, 'descend');
    nKeep     = max(1, min(nSurvive, round(nSurvive * prm.TOP_POINT_RATIO)));
    keepIdx   = pOrd(1:nKeep);

    selRange = pointRange(keepIdx);
    selAz    = pointAz(keepIdx);
    selEl    = pointEl(keepIdx);
    selPower = pointPower(keepIdx);
    selVel   = pointDopp(keepIdx) * prm.velRes; % Doppler bin 換算為徑向速度 (m/s)

    % --- Stage 5C：球面座標轉直角座標 (+X 橫向, +Y 前向距離, +Z 高度) ---
    % Power_dB 以單幀最強點正規化至 <= 0 dB，僅供深度學習體素強度編碼與視覺化著色
    Xpc           = selRange .* cosd(selEl) .* sind(selAz);
    Ypc           = selRange .* cosd(selEl) .* cosd(selAz);
    Zpc           = selRange .* sind(selEl);
    pointPower_dB = 10 * log10(selPower / max(max(selPower), eps));

    pc = [Xpc, Ypc, Zpc, pointPower_dB, selVel];
end

%% ========================================================================
%  局部副程式 2：2D 到達角 (AoA) 估計核心 (CAPON / OMP / MUSIC / BARTLETT)
% =========================================================================
%  輸入：
%    Z      - [Ns x 192] 空間快照矩陣 (Ns = nInlierDopp)
%    A      - [192 x Ngrid] 導向向量字典
%    A_norm - [192 x Ngrid] 單位範數導向向量字典
%    azList, elList - [1 x Ngrid] 對應之方位角與仰角清單 (度)
%    method - 'CAPON' | 'OMP' | 'MUSIC' | 'BARTLETT'
%    cfg    - aoaCfg 演算法參數結構體
%  輸出：
%    peakIdx   - 偵測到之網格索引向量
%    peakPower - 各角度峰值對應之線性空間功率
% =========================================================================
function [peakIdx, peakPower] = estimate_aoa_2d(Z, A, A_norm, azList, elList, method, cfg)
    % 使用非共軛轉置 Z.' (尺寸 [192 x Ns])，確保方向角相位符號與 Z * conj(A) 一致
    X  = Z.';
    M  = size(X, 1);
    Ns = size(X, 2);

    switch upper(method)
        case 'CAPON'
            % 對角載入 Capon (MVDR)：P(theta) = 1 / (a^H (R + dl*I)^(-1) a)
            R    = (X * X') / Ns;
            R    = 0.5 * (R + R'); % 強制 Hermitian 對稱消除浮點數誤差
            dl   = max(cfg.caponDiagLoad * real(trace(R)) / M, 1e-12);
            R_dl = R + dl * eye(M);

            % 優先使用 Cholesky 分解求解二次型，兼顧速度與數值精度
            [L, flag] = chol(R_dl, 'lower');
            if flag == 0
                V     = L \ A;
                denom = real(sum(abs(V).^2, 1));
            else
                W     = R_dl \ A;
                denom = real(sum(conj(A) .* W, 1));
            end
            P = 1 ./ max(denom, eps);

            peakIdx   = pick_separated_peaks(P, azList, elList, cfg.Npick, cfg.minAzSep, cfg.minElSep);
            peakPower = P(peakIdx).';

        case 'OMP'
            % 同步正交匹配追蹤 (SOMP)：跨 Ns 個 Doppler 快照聯合稀疏重建
            Res        = X;
            origEnergy = sum(abs(X(:)).^2);
            omega      = zeros(0, 1);
            Coeff      = zeros(0, Ns);

            if origEnergy > 0
                for t = 1:cfg.Npick
                    % 計算各原子與當前殘差矩陣之平均相關功率
                    corrPower = mean(abs(A_norm' * Res).^2, 2);

                    % 遮蔽已選峰值周圍之分離保護區，避免重複選取鄰近網格
                    if ~isempty(omega)
                        azSel   = reshape(azList(omega), 1, []);
                        elSel   = reshape(elList(omega), 1, []);
                        blocked = any((abs(azList(:) - azSel) < cfg.minAzSep) & ...
                                      (abs(elList(:) - elSel) < cfg.minElSep), 2);
                        corrPower(blocked) = -inf;
                    end

                    [maxCorr, bestIdx] = max(corrPower);
                    if ~isfinite(maxCorr) || maxCorr <= 0
                        break;
                    end

                    % 最小平方法正交投影並更新殘差
                    prevResEnergy = sum(abs(Res(:)).^2);
                    omegaCand     = [omega; bestIdx]; %#ok<AGROW>
                    As            = A_norm(:, omegaCand);
                    CoeffCand     = As \ X;
                    ResNew        = X - As * CoeffCand;
                    newResEnergy  = sum(abs(ResNew(:)).^2);

                    % 若能量下降幅度低於門檻則提早停止，避免擬合背景雜訊
                    if t > 1 && (prevResEnergy - newResEnergy) / origEnergy < cfg.ompMinDropRatio
                        break;
                    end

                    omega = omegaCand;
                    Coeff = CoeffCand;
                    Res   = ResNew;
                end
            end

            peakIdx   = omega;
            peakPower = mean(abs(Coeff).^2, 2);

        case 'MUSIC'
            % 2D-MUSIC 子空間法：透過經濟型 SVD 直接取得左奇異向量 (訊號子空間 Us)
            [U, S, ~] = svd(X, 'econ');
            eigVals   = diag(S).^2;
            if isempty(eigVals) || eigVals(1) <= 0
                peakIdx   = zeros(0, 1);
                peakPower = zeros(0, 1);
                return;
            end

            % 自動依特徵值能量比例決定訊號源個數 K
            K_auto = sum(eigVals >= cfg.musicEigRatio * eigVals(1));
            K      = max(1, min([K_auto, cfg.musicMaxSources, max(1, size(U, 2) - 1)]));
            Us     = U(:, 1:K);

            % 利用雜訊子空間正交投影恆等式：||Un^H a||^2 = 1 - ||Us^H a||^2
            proj    = Us' * A_norm;
            denom   = max(1 - real(sum(abs(proj).^2, 1)), 1e-10);
            P_music = 1 ./ denom;

            peakIdx = pick_separated_peaks(P_music, azList, elList, cfg.Npick, cfg.minAzSep, cfg.minElSep);
            if isempty(peakIdx)
                peakPower = zeros(0, 1);
            else
                % 以匹配濾波能量作為該峰值之物理功率估計 (因 MUSIC 偽譜峰高非線性對應真實功率)
                peakPower = mean(abs(A_norm(:, peakIdx)' * X).^2, 2);
            end

        case 'BARTLETT'
            % 傳統 Bartlett 波束成形：P(theta) = mean(|Z * conj(A)|^2)
            beamOut   = Z * conj(A);
            P         = mean(abs(beamOut).^2, 1);
            peakIdx   = pick_separated_peaks(P, azList, elList, cfg.Npick, cfg.minAzSep, cfg.minElSep);
            peakPower = P(peakIdx).';

        otherwise
            error('不支援的 AOA_METHOD：%s（僅支援 CAPON / OMP / MUSIC / BARTLETT）', method);
    end
end

%% ========================================================================
%  局部副程式 3：貪婪式 2D 角度峰值分離挑選 (非極大值抑制 NMS 概念)
% =========================================================================
function idxOut = pick_separated_peaks(P, azList, elList, Npick, minAzSep, minElSep)
    [~, order] = sort(P, 'descend');
    idxOut     = zeros(0, 1);
    for ii = 1:numel(order)
        g = order(ii);
        if isempty(idxOut)
            idxOut(end+1, 1) = g; %#ok<AGROW>
        else
            azSep = abs(azList(g) - azList(idxOut));
            elSep = abs(elList(g) - elList(idxOut));
            if ~any(azSep < minAzSep & elSep < minElSep)
                idxOut(end+1, 1) = g; %#ok<AGROW>
            end
        end
        if numel(idxOut) >= Npick
            break;
        end
    end
end

%% ========================================================================
%  局部副程式 4：自動配對對應現場照片 (相容無補零與補零檔名，支援 .jpg/.png)
% =========================================================================
function [imgPath, imgName] = find_scene_photo(imgFolder, carTag, frameNum, frameNumStr)
    imgPath        = '';
    imgName        = sprintf('%s-%d.png', carTag, frameNum);
    candidateNames = {
        sprintf('%s-%d.jpg', carTag, frameNum), ...
        sprintf('%s-%d.png', carTag, frameNum), ...
        sprintf('%s-%s.jpg', carTag, frameNumStr), ...
        sprintf('%s-%s.png', carTag, frameNumStr)
    };
    for cIdx = 1:numel(candidateNames)
        testPath = fullfile(imgFolder, candidateNames{cIdx});
        if isfile(testPath)
            imgPath = testPath;
            imgName = candidateNames{cIdx};
            break;
        end
    end
end

%% ========================================================================
%  局部副程式 5：背景繪製並匯出 3D 點雲圖 (.png)，色階動態貼合 Top-P% 分佈
% =========================================================================
function save_pointcloud_png(pc, savePath, methodTag, carTag, matName, imgPath, imgName, ...
                             maxRange, rangeAxis, includePhoto)
    if includePhoto
        fig = figure('Color', 'w', 'Position', [100, 100, 1400, 600], 'Visible', 'off');
        tlo = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
        ax1 = nexttile(tlo, 1);
    else
        fig = figure('Color', 'w', 'Position', [100, 100, 760, 620], 'Visible', 'off');
        tlo = tiledlayout(fig, 1, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
        ax1 = nexttile(tlo, 1);
    end

    if ~isempty(pc)
        scatter3(ax1, pc(:,1), pc(:,2), pc(:,3), 28, pc(:,4), 'filled');
        cMin = min(pc(:,4));
        if ~isfinite(cMin) || cMin >= -1
            cMin = -10;
        end
    else
        scatter3(ax1, nan, nan, nan);
        cMin = -40;
    end

    hold(ax1, 'on');
    plot3(ax1, 0, 0, 0, 'kp', 'MarkerFaceColor', 'k', 'MarkerSize', 12); % 標示雷達原點 (0,0,0)
    grid(ax1, 'on'); box(ax1, 'on');
    view(ax1, 35, 24);
    xlabel(ax1, 'X: Lateral (m)');
    ylabel(ax1, 'Y: Forward Range (m)');
    zlabel(ax1, 'Z: Height (m)');
    title(ax1, sprintf('3D Radar Point Cloud [%s]', strrep(methodTag, '_', '\_')));
    cb = colorbar(ax1);
    cb.Label.String = 'Relative Power (dB)';
    caxis(ax1, [cMin, 0]);

    maxPlotRange = min(maxRange, max(rangeAxis));
    xlim(ax1, [-maxPlotRange, maxPlotRange]);
    ylim(ax1, [0, maxPlotRange]);
    zlim(ax1, [-5, 5]);

    if includePhoto
        ax2 = nexttile(tlo, 2);
        if ~isempty(imgPath)
            imshow(imread(imgPath), 'Parent', ax2);
            title(ax2, sprintf('Scene Photo: %s', imgName));
        else
            axis(ax2, 'off');
            text(ax2, 0.5, 0.5, sprintf('找不到對應照片：\n%s', imgName), ...
                 'HorizontalAlignment', 'center', 'Color', 'r', 'FontSize', 12);
        end
    end

    title(tlo, sprintf('%s | %s | %s (Points: %d)', ...
          carTag, strrep(matName, '_', '\_'), strrep(methodTag, '_', '\_'), size(pc, 1)), ...
          'FontSize', 13, 'FontWeight', 'bold');

    exportgraphics(fig, savePath, 'Resolution', 150);
    close(fig);
end

%% ========================================================================
%  局部副程式 6：將單一車輛之所有影格合成並輸出為無限循環 .gif 動畫檔
% =========================================================================
function save_car_gif(framesData, gifOutPath, methodTag, carTag, ...
                      maxRange, rangeAxis, includePhoto, frameDelay)
    if includePhoto
        fig = figure('Color', 'w', 'Position', [50, 120, 1600, 580], ...
                     'Name', sprintf('Generating GIF: %s [%s]', carTag, methodTag), ...
                     'Visible', 'on');
        tlo = tiledlayout(fig, 1, 5, 'TileSpacing', 'compact', 'Padding', 'compact');
        ax1 = nexttile(tlo, 1, [1, 2]);
    else
        fig = figure('Color', 'w', 'Position', [100, 100, 760, 620], ...
                     'Name', sprintf('Generating GIF: %s [%s]', carTag, methodTag), ...
                     'Visible', 'on');
        tlo = tiledlayout(fig, 1, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
        ax1 = nexttile(tlo, 1);
    end

    hScatter = scatter3(ax1, nan, nan, nan, 28, nan, 'filled');
    hold(ax1, 'on');
    plot3(ax1, 0, 0, 0, 'kp', 'MarkerFaceColor', 'k', 'MarkerSize', 12);
    grid(ax1, 'on'); box(ax1, 'on');
    view(ax1, 35, 24);
    xlabel(ax1, 'X: Lateral (m)');
    ylabel(ax1, 'Y: Forward Range (m)');
    zlabel(ax1, 'Z: Height (m)');
    title(ax1, sprintf('3D Radar Point Cloud [%s]', strrep(methodTag, '_', '\_')));
    cb = colorbar(ax1);
    cb.Label.String = 'Relative Power (dB)';
    caxis(ax1, [-30, 0]);

    maxPlotRange = min(maxRange, max(rangeAxis));
    xlim(ax1, [-maxPlotRange, maxPlotRange]);
    ylim(ax1, [0, maxPlotRange]);
    zlim(ax1, [-5, 5]);

    if includePhoto
        ax2       = nexttile(tlo, 3, [1, 3]);
        hImg      = imshow(zeros(720, 1280, 3, 'uint8'), 'Parent', ax2);
        axis(ax2, 'image');
        hImgTitle = title(ax2, 'Scene Photo');
    end

    numFrames = numel(framesData);
    for k = 1:numFrames
        if ~isvalid(fig)
            warning('圖窗已提前關閉，中斷 GIF 寫入：%s', gifOutPath);
            return;
        end

        pc = framesData(k).pc;
        if ~isempty(pc)
            set(hScatter, 'XData', pc(:,1), 'YData', pc(:,2), ...
                          'ZData', pc(:,3), 'CData', pc(:,4));
            cMin = min(pc(:,4));
            if isfinite(cMin) && cMin < -1
                caxis(ax1, [cMin, 0]);
            end
        else
            set(hScatter, 'XData', nan, 'YData', nan, 'ZData', nan, 'CData', nan);
        end

        if includePhoto
            if ~isempty(framesData(k).imgPath)
                img = imread(framesData(k).imgPath);
                if size(img, 3) == 1
                    img = repmat(img, 1, 1, 3);
                end
                [imgH, imgW, ~] = size(img);
                set(hImg, 'CData', img);
                xlim(ax2, [0.5, imgW + 0.5]);
                ylim(ax2, [0.5, imgH + 0.5]);
                set(hImgTitle, 'String', sprintf('Photo: %s (%dx%d)', ...
                    framesData(k).imgName, imgW, imgH), 'Color', 'k');
            else
                set(hImg, 'CData', zeros(720, 1280, 3, 'uint8'));
                xlim(ax2, [0.5, 1280.5]);
                ylim(ax2, [0.5, 720.5]);
                set(hImgTitle, 'String', sprintf('找不到照片: %s', ...
                    framesData(k).imgName), 'Color', 'r');
            end
        end

        title(tlo, sprintf('[Frame %d/%d] %s | %s | %s (Points: %d)', ...
              k, numFrames, carTag, strrep(framesData(k).matName, '_', '\_'), ...
              strrep(methodTag, '_', '\_'), size(pc, 1)), 'FontSize', 13, 'FontWeight', 'bold');

        drawnow;

        frame       = getframe(fig);
        im          = frame2im(frame);
        [imind, cm] = rgb2ind(im, 256);
        if k == 1
            imwrite(imind, cm, gifOutPath, 'gif', 'Loopcount', inf, 'DelayTime', frameDelay);
        else
            imwrite(imind, cm, gifOutPath, 'gif', 'WriteMode', 'append', 'DelayTime', frameDelay);
        end
    end

    close(fig);
    fprintf('  --> GIF 已儲存完成：%s\n', gifOutPath);
end
