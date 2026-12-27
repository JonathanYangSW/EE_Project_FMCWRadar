clear; close all; clc;

%% ========================================================================
% 1. 使用者設定：路徑、AoA 演算法、Doppler 離群點消除與 Top-P% 比例篩選
% ========================================================================
rootFolder   = fullfile('.', 'raw_data');               % 【請修改】包含 carXX 原始 ADC 資料與 images 的母資料夾
outPngRoot   = fullfile(rootFolder, 'images');          % 【請修改】輸出 3D 點雲圖 (.png) 的資料夾
outMatRoot   = fullfile('..', 'data', 'point_clouds');  % 【請修改】輸出點雲數據 (.mat) 的資料夾

% 選擇角度估計演算法：'CAPON' (推薦) | 'OMP' (壓縮感知) | 'MUSIC' | 'BARTLETT'
AOA_METHOD   = 'BARTLETT';

% --- GIF 動畫輸出設定 ---
outGifRoot      = fullfile('..', 'data', 'point_clouds_gif');
SAVE_GIF        =  true;                    % 是否為每組所選車輛產生 .gif 動畫
GIF_FRAME_DELAY = 0.3;                     % GIF 每張畫面停留秒數 (0.3 秒約 3.3 FPS)

% 輸出控制開關
SAVE_PNG            = true;   % 是否將 3D 點雲圖存成 .png 到 outPngRoot
SAVE_MAT            = true;   % 是否將點雲存成 .mat 到 outMatRoot (供 Python 訓練)
INCLUDE_SCENE_PHOTO = true;   % 存 .png 時是否右側並排現場照片 (false = 僅輸出純 3D 點雲圖)
EXPORT_5D_VELOCITY  = false;  % false: storedata/points 維持 (N,4) 相容舊版 train.py；true: 升級為 (N,5) 含速度
                              % (不論 true/false，.mat 內都會額外附存 points_5d 與 velocity 欄位)

% --- 【新增】比例篩選設定 (完全取代純 dB 門檻) ---
% Stage 3 全距離閘 (~187 bins x 8 peaks ≈ 1496 候選點)，取前 10% 約保留 120~160 個高信賴車體點
% 若改用 OMP (會提早停止、總候選點較少)，可將 TOP_POINT_RATIO 調高至 0.15 ~ 0.25
TOP_POINT_RATIO     = 0.10;   % 保留前 10% (0.10) 最強能量點

% --- 【新增】Doppler FFT 與速度離群點消除設定 ---
doppCfg.enableMtiNotch      = true;   % 是否濾除零都卜勒靜態背景雜波 (靜止車輛量測請改 false)
doppCfg.mtiNotchHalfWidth   = 2;      % 零速濾除半寬 (bins)：2 代表濾除 -2~+2 (即第 31~35 格)
doppCfg.rdTopRatioForEst    = 0.03;   % 取 Range-Doppler 圖前 3% 強能單元來估計主目標速度中心
doppCfg.doppOutlierSigma    = 2.5;    % [第一層-頻譜域] MAD 速度離群門檻 (倍數，越小越嚴格)
doppCfg.minDoppSpreadBins   = 3.0;    % 速度分佈標準差下限 (bins)，避免剛體目標被過度收窄
doppCfg.minKeepDoppBins     = 12;     % 至少保留的 Doppler 快照數 (確保 Capon/MUSIC 共變異數穩定)
doppCfg.velRefTopRatio      = 0.25;   % [第二層-點雲域] 取前 25% 高能候選點計算穩健速度中位數與 MAD
doppCfg.pointOutlierSigma   = 2.5;    % [第二層-點雲域] 逐點速度離群點剔除門檻 (MAD 倍數)
doppCfg.minPointSpreadBins  = 2.0;    % 逐點速度 MAD 下限 (bins)
doppCfg.tdmChirpPeriod_s    = 720e-6; % 12-TX TDM 有效 Chirp 週期 (秒，僅供換算 m/s，不影響離群判定)

% --- AoA 演算法參數 ---
aoaCfg.Npick           = 16;      % 每個距離閘最多挑選角度峰值數
aoaCfg.minAzSep        = 2;      % 最小方位角分離度 (度)
aoaCfg.minElSep        = 3;      % 最小仰角分離度 (度)
aoaCfg.caponDiagLoad   = 0.08;   % [CAPON] 對角載入係數 (Doppler 篩選後快照較少，略增確保穩健)
aoaCfg.ompMinDropRatio = 0.015;  % [OMP]   殘差能量下降門檻
aoaCfg.musicEigRatio   = 0.08;   % [MUSIC] 特徵值能量比門檻 (自動決定訊號源數 K)
aoaCfg.musicMaxSources = 8;      % [MUSIC] 訊號子空間最大維度上限

%% ========================================================================
% 2. 搜尋現有車輛資料夾並由使用者選擇 (支援單選、複選或全部處理)
% ========================================================================
allItems   = dir(fullfile(rootFolder, '*car*'));
subFolders = allItems([allItems.isdir] & ~ismember({allItems.name}, {'.', '..'}));

if isempty(subFolders)
    error('在 %s 中找不到任何名稱包含 car 的資料夾！', rootFolder);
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

imgFolder = fullfile(rootFolder, 'images');

%% ========================================================================
% 3. 預先計算固定雷達參數、Doppler 窗函數與 192 通道導向向量字典
% ========================================================================
% 物理距離觀測區間 (Stage 3 將對此區間內「所有」距離閘完整掃描，不做 dB/Top-K 刪減)
% 若要涵蓋全部 0~15.1m (256 bins)，可改設 RANGE_MIN_M = 0; RANGE_MAX_M = inf;
RANGE_MIN_M = 4.0;
RANGE_MAX_M = 15.0;

azGrid = -75:1:75;
elGrid = -10:1:10;

c             = 3e8;
fc            = 78.26378e9;
lambda        = c / fc;
numADCSample  = 256;
numChirps     = 64;
adcSampleRate = 8e6;
chirpSlope    = 78.986e12;
rangeFFTSize  = 256;

chirpRampTime   = numADCSample / adcSampleRate;
chirpBandwidth  = chirpSlope * chirpRampTime;
rangeResolution = c / (2 * chirpBandwidth);
rangeBinSize    = rangeResolution * numADCSample / rangeFFTSize;

Npos              = rangeFFTSize;
rangeAxis         = (0:Npos-1).' * rangeBinSize;
rangeCompensation = (max(rangeAxis, 1.0)).^2.5;

% 快時間 Hann 窗 (Range FFT)
n      = (0:numADCSample-1).';
wRange = reshape(0.5 - 0.5*cos(2*pi*n/(numADCSample-1)), [numADCSample 1 1 1]);

% 【新增】慢時間 Hann 窗與 Doppler 軸 (Doppler FFT)
m           = (0:numChirps-1);
wDopp       = reshape(0.5 - 0.5*cos(2*pi*m/(numChirps-1)), [1 numChirps 1 1]);
doppBinAxis = (-numChirps/2 : numChirps/2 - 1).';   % [-32, ..., 0, ..., 31]，第 33 格為零速
velRes      = lambda / (2 * numChirps * doppCfg.tdmChirpPeriod_s);

% 建立 192 虛擬天線陣列 (12 TX x 16 RX)
TI_Cascade_TX_position_azi = [11 10 9 32 28 24 20 16 12 8 4 0];
TI_Cascade_TX_position_ele = [ 6  4 1  0  0  0  0  0  0 0 0 0];
TI_Cascade_RX_position_azi = [11:14 50:53 46:49 0:3];
TI_Cascade_RX_position_ele = zeros(1, 16);

TxToEnable       = 12:-1:1;
RxForMIMOProcess = [13 14 15 16 1 2 3 4 9 10 11 12 5 6 7 8];

D_TX     = TI_Cascade_TX_position_azi(TxToEnable);
D_TX_ele = TI_Cascade_TX_position_ele(TxToEnable);
D_RX     = TI_Cascade_RX_position_azi(RxForMIMOProcess);
D_RX_ele = TI_Cascade_RX_position_ele(RxForMIMOProcess);

D192 = zeros(192, 2);
idx  = 0;
for itx = 1:12
    for irx = 1:16
        idx = idx + 1;
        D192(idx, 1) = D_TX(itx) + D_RX(irx);
        D192(idx, 2) = D_TX_ele(itx) + D_RX_ele(irx);
    end
end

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
A_norm = A / sqrt(size(A, 1)); % 單位範數字典 (供 OMP / MUSIC 使用)

% 打包固定參數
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
% 4. 逐一處理所選車輛資料夾，並輸出點雲圖 (.png)、數據檔 (.mat) 與動畫 (.gif)
% ========================================================================
methodTag  = upper(AOA_METHOD);
ratioTag   = sprintf('TOP%02d', round(TOP_POINT_RATIO * 100));
fullTag    = sprintf('%s_DOPP_%s', methodTag, ratioTag);
totalFiles = 0;

for sIdx = 1:numel(selectedFolders)
    targetFolder = selectedFolders{sIdx};
    matFolder    = fullfile(rootFolder, targetFolder);

    tokens = regexp(targetFolder, '(car\d+)', 'tokens');
    if isempty(tokens)
        warning('資料夾名稱無法辨識 carXX，略過：%s', targetFolder);
        continue;
    end
    carTag = tokens{1}{1};

    carPngOutDir = fullfile(outPngRoot, [carTag, '_', fullTag]);
    carMatOutDir = fullfile(outMatRoot, carTag);
    if SAVE_PNG && ~exist(carPngOutDir, 'dir'), mkdir(carPngOutDir); end
    if SAVE_MAT && ~exist(carMatOutDir, 'dir'), mkdir(carMatOutDir); end
    if SAVE_GIF && ~exist(outGifRoot, 'dir'),   mkdir(outGifRoot);   end

    framesData = struct('pc', {}, 'imgPath', {}, 'imgName', {}, 'matName', {});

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

        S = load(matFullPath, 'adcData');
        if ~isfield(S, 'adcData') || ~isequal(size(S.adcData), [256 64 16 12])
            warning('  略過異常檔案：%s', matName);
            continue;
        end

        % 解算 5D 點雲 [X, Y, Z, Power_dB, Velocity_mps]
        tStart = tic;
        [pc, procInfo] = process_adc_to_pointcloud(S.adcData, radarPrm, AOA_METHOD, aoaCfg, doppCfg);
        tCost  = toc(tStart);

        [imgPath, imgName] = find_scene_photo(imgFolder, carTag, frameNum, frameNumStr);

        % --- 輸出 1：儲存點雲數據 .mat ---
        if SAVE_MAT
            points_5d = single(pc);
            velocity  = single(pc(:, 5));
            if EXPORT_5D_VELOCITY
                storedata = points_5d;
            else
                storedata = points_5d(:, 1:4); % 相容 (N,4) 訓練腳本
            end
            points = storedata;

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

        % --- 輸出 2：背景繪製並儲存 3D 點雲圖 .png ---
        if SAVE_PNG
            outPngPath = fullfile(carPngOutDir, sprintf('%s_%s_%s.png', carTag, frameNumStr, fullTag));
            save_pointcloud_png(pc, outPngPath, fullTag, carTag, matName, imgPath, imgName, ...
                                RANGE_MAX_M, rangeAxis, INCLUDE_SCENE_PHOTO);
        end

        % --- 快取影格供 GIF 合成 ---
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

    % --- 合成單台車之 .gif 動畫 ---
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
% 局部副程式 1：單幀訊號處理 (Doppler FFT + 完整 Stage 3 + Top-P% 比例篩選)
% ========================================================================
function [pc, info] = process_adc_to_pointcloud(adcData, prm, aoaMethod, aoaCfg, doppCfg)
    info = struct('nRangeBins', 0, 'nInlierDopp', 0, 'medDoppBin', 0, ...
                  'nRawPoints', 0, 'nVelInlierPts', 0);

    % --- Stage 1 & 2A：快時間前處理與 1D Range FFT ---
    x      = adcData - mean(adcData, 1);
    x      = x .* prm.wRange;
    Xrange = fft(x, prm.rangeFFTSize, 1); % [256 x 64 x 16 x 12]

    % --- Stage 2B：【啟用】慢時間加窗與 64 點 Doppler FFT ---
    Xdopp = fftshift(fft(Xrange .* prm.wDopp, prm.numChirps, 2), 2); % [256 x 64 x 16 x 12]

    % --- Stage 3：【修改】完整距離候選 (不降低運算量：刪除 dB 門檻與 MAX_RANGE_BINS 截斷) ---
    % 保留物理觀測區間內「全部」距離閘，不依 dB 預先剔除任何距離切片
    rangeMask     = (prm.rangeAxis >= prm.RANGE_MIN_M) & (prm.rangeAxis <= prm.RANGE_MAX_M);
    candidateBins = find(rangeMask);
    info.nRangeBins = numel(candidateBins);
    if isempty(candidateBins)
        pc = zeros(0, 5);
        return;
    end

    % --- Stage 2C：第一層速度離群點濾除 (頻譜域 MTI + 穩健 MAD 速度帶鎖定) ---
    % 計算完整 Range-Doppler 能量圖 (加計距離衰減補償)
    rdPower = sum(sum(abs(Xdopp).^2, 3), 4);                              % [256 x 64]
    rdPower = reshape(rdPower(1:prm.Npos, :), prm.Npos, prm.numChirps) .* prm.rangeCompensation;

    % 建立初始允許的 Doppler 通道遮罩 (可選濾除零速靜態雜波)
    validDoppMask = true(1, prm.numChirps);
    if doppCfg.enableMtiNotch
        validDoppMask(abs(prm.doppBinAxis) <= doppCfg.mtiNotchHalfWidth) = false;
    end
    if ~any(validDoppMask)
        validDoppMask = true(1, prm.numChirps);
    end
    validDoppIdx  = find(validDoppMask);
    validDoppBins = prm.doppBinAxis(validDoppIdx);

    % 取候選距離區間內 Range-Doppler 圖前 rdTopRatioForEst 強能單元估計主目標速度帶 (非 dB 門檻)
    rdSub     = rdPower(candidateBins, validDoppIdx);
    rdVec     = rdSub(:);
    [~, rdOrd] = sort(rdVec, 'descend');
    nEstCells  = max(1, min(numel(rdVec), round(numel(rdVec) * doppCfg.rdTopRatioForEst)));
    topLinear  = rdOrd(1:nEstCells);
    [~, topDoppCol] = ind2sub(size(rdSub), topLinear);
    topDoppVals     = validDoppBins(topDoppCol);

    % 以中位數與 MAD (Median Absolute Deviation) 穩健鎖定主速度區間，排除異常高速/雜訊速度通道
    medDopp   = median(topDoppVals);
    madDopp   = 1.4826 * median(abs(topDoppVals - medDopp));
    effSpread = max(madDopp, doppCfg.minDoppSpreadBins);

    inlierLocal = abs(validDoppBins - medDopp) <= (doppCfg.doppOutlierSigma * effSpread);
    inlierDoppIdx = validDoppIdx(inlierLocal);

    % 確保保留足夠快照數 (供 Capon/MUSIC 維持共變異數矩陣品質)
    minKeep = min(doppCfg.minKeepDoppBins, numel(validDoppIdx));
    if numel(inlierDoppIdx) < minKeep
        [~, nearOrd]  = sort(abs(validDoppBins - medDopp), 'ascend');
        inlierDoppIdx = sort(validDoppIdx(nearOrd(1:minKeep)));
    end

    inlierDoppBins  = prm.doppBinAxis(inlierDoppIdx);
    nInlierDopp     = numel(inlierDoppIdx);
    info.nInlierDopp = nInlierDopp;
    info.medDoppBin  = medDopp;

    % 僅保留速度內點對應之 Doppler 子張量，並依此計算距離能量權重
    Xdopp_inlier = Xdopp(:, inlierDoppIdx, :, :); % [256 x nInlierDopp x 16 x 12]
    rangePower   = sum(sum(mean(abs(Xdopp_inlier).^2, 2), 3), 4);
    rangePower   = reshape(rangePower(1:prm.Npos), [], 1) .* prm.rangeCompensation;

    % --- Stage 4：對「所有」候選距離閘執行 192 通道 2D 角度估計與逐點速度解算 ---
    maxPts      = numel(candidateBins) * aoaCfg.Npick;
    pointRange  = zeros(maxPts, 1);
    pointAz     = zeros(maxPts, 1);
    pointEl     = zeros(maxPts, 1);
    pointPower  = zeros(maxPts, 1);
    pointDopp   = zeros(maxPts, 1);
    ptCount     = 0;

    for ib = 1:numel(candidateBins)
        k = candidateBins(ib);

        % 重排為 [nInlierDopp x 192] (欄位順序與 D192 完全一致：irx 先變、itx 後變)
        tmp = permute(Xdopp_inlier(k, :, 1:16, 1:12), [2, 3, 4, 1]); % [nInlierDopp x 16 x 12]
        Z   = reshape(tmp, nInlierDopp, 192);

        [peakIdx, peakPower] = estimate_aoa_2d( ...
            Z, prm.A, prm.A_norm, prm.azList, prm.elList, aoaMethod, aoaCfg);

        nP = numel(peakIdx);
        if nP > 0
            % 對每個偵測到的角度峰值做空間聚焦，直接取出該 3D 散射點的最強 Doppler 速度
            doppSpec         = abs(Z * conj(prm.A(:, peakIdx))).^2; % [nInlierDopp x nP]
            [~, bestDoppRow] = max(doppSpec, [], 1);
            peakDoppBins     = inlierDoppBins(bestDoppRow);

            idxRange = (ptCount + 1):(ptCount + nP);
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

    pointRange = pointRange(1:ptCount);
    pointAz    = pointAz(1:ptCount);
    pointEl    = pointEl(1:ptCount);
    pointPower = pointPower(1:ptCount);
    pointDopp  = pointDopp(1:ptCount);
    info.nRawPoints = ptCount;

    % --- Stage 5A：第二層點雲級速度離群點剔除 (MAD 穩健統計) ---
    % 先由高能候選點 (前 velRefTopRatio) 估計真實目標速度分佈，避免空距離閘雜訊拉偏中位數
    [~, pOrdAll] = sort(pointPower, 'descend');
    nRef         = max(1, min(ptCount, round(ptCount * doppCfg.velRefTopRatio)));
    refDopp      = pointDopp(pOrdAll(1:nRef));

    ptMedDopp    = median(refDopp);
    ptMadDopp    = 1.4826 * median(abs(refDopp - ptMedDopp));
    ptEffSpread  = max(ptMadDopp, doppCfg.minPointSpreadBins);

    velKeep = abs(pointDopp - ptMedDopp) <= (doppCfg.pointOutlierSigma * ptEffSpread);
    if ~any(velKeep)
        velKeep = true(ptCount, 1); % 防呆保護
    end

    pointRange = pointRange(velKeep);
    pointAz    = pointAz(velKeep);
    pointEl    = pointEl(velKeep);
    pointPower = pointPower(velKeep);
    pointDopp  = pointDopp(velKeep);
    nSurvive   = numel(pointPower);
    info.nVelInlierPts = nSurvive;

    % --- Stage 5B：【修改】純比例 Top-P% 篩選 (完全刪除固定 dB 數值門檻) ---
    [~, pOrd] = sort(pointPower, 'descend');
    nKeep     = max(1, min(nSurvive, round(nSurvive * prm.TOP_POINT_RATIO)));
    keepIdx   = pOrd(1:nKeep);

    selRange = pointRange(keepIdx);
    selAz    = pointAz(keepIdx);
    selEl    = pointEl(keepIdx);
    selPower = pointPower(keepIdx);
    selVel   = pointDopp(keepIdx) * prm.velRes; % 換算為徑向速度 (m/s)

    % --- Stage 5C：球面轉直角座標 (Power_dB 僅作相對強度紀錄與著色，不作門檻判斷) ---
    Xpc           = selRange .* cosd(selEl) .* sind(selAz);
    Ypc           = selRange .* cosd(selEl) .* cosd(selAz);
    Zpc           = selRange .* sind(selEl);
    pointPower_dB = 10 * log10(selPower / max(max(selPower), eps));

    pc = [Xpc, Ypc, Zpc, pointPower_dB, selVel];
end

%% ========================================================================
% 局部副程式 2：2D 角度估計核心 (CAPON / OMP / MUSIC / BARTLETT)
% ========================================================================
function [peakIdx, peakPower] = estimate_aoa_2d(Z, A, A_norm, azList, elList, method, cfg)
    % 非共軛轉置 Z.'，確保方向角相位定義與 Z * conj(A) 完全一致
    X  = Z.';
    M  = size(X, 1);
    Ns = size(X, 2);

    switch upper(method)
        case 'CAPON'
            R    = (X * X') / Ns;
            R    = 0.5 * (R + R');
            dl   = max(cfg.caponDiagLoad * real(trace(R)) / M, 1e-12);
            R_dl = R + dl * eye(M);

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
            Res        = X;
            origEnergy = sum(abs(X(:)).^2);
            omega      = zeros(0, 1);
            Coeff      = zeros(0, Ns);

            if origEnergy > 0
                for t = 1:cfg.Npick
                    corrPower = mean(abs(A_norm' * Res).^2, 2);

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

                    prevResEnergy = sum(abs(Res(:)).^2);
                    omegaCand     = [omega; bestIdx]; %#ok<AGROW>
                    As            = A_norm(:, omegaCand);
                    CoeffCand     = As \ X;
                    ResNew        = X - As * CoeffCand;
                    newResEnergy  = sum(abs(ResNew(:)).^2);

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
            [U, S, ~] = svd(X, 'econ');
            eigVals   = diag(S).^2;
            if isempty(eigVals) || eigVals(1) <= 0
                peakIdx   = zeros(0, 1);
                peakPower = zeros(0, 1);
                return;
            end

            K_auto = sum(eigVals >= cfg.musicEigRatio * eigVals(1));
            K      = max(1, min([K_auto, cfg.musicMaxSources, max(1, size(U, 2) - 1)]));
            Us     = U(:, 1:K);

            proj    = Us' * A_norm;
            denom   = max(1 - real(sum(abs(proj).^2, 1)), 1e-10);
            P_music = 1 ./ denom;

            peakIdx = pick_separated_peaks(P_music, azList, elList, cfg.Npick, cfg.minAzSep, cfg.minElSep);
            if isempty(peakIdx)
                peakPower = zeros(0, 1);
            else
                peakPower = mean(abs(A_norm(:, peakIdx)' * X).^2, 2);
            end

        case 'BARTLETT'
            beamOut   = Z * conj(A);
            P         = mean(abs(beamOut).^2, 1);
            peakIdx   = pick_separated_peaks(P, azList, elList, cfg.Npick, cfg.minAzSep, cfg.minElSep);
            peakPower = P(peakIdx).';

        otherwise
            error('不支援的 AOA_METHOD：%s', method);
    end
end

%% ========================================================================
% 局部副程式 3：角度峰值分離挑選
% ========================================================================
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
% 局部副程式 4：自動配對對應現場照片 (相容無補零與補零檔名)
% ========================================================================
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
% 局部副程式 5：背景輸出點雲圖 (.png)，色階動態貼合 Top-P% 能量分佈
% ========================================================================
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
    plot3(ax1, 0, 0, 0, 'kp', 'MarkerFaceColor', 'k', 'MarkerSize', 12);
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
% 局部副程式 6：將單一車輛之所有影格合成並輸出為 .gif 動畫檔
% ========================================================================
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
