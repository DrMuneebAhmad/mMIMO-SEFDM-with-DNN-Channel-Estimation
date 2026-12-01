function out = adaptive_sefdm_demo(nCalibration, nTest, makePlots, outputDir)
% Inspired by M. Ahmad, M. S. Sarwar, and S. Y. Shin, "Deep-Learning-Assisted
% Channel Estimation for Adaptive Parameter Selection in mMIMO-SEFDM," IEEE IoT J., 2025.
% DOI: 10.1109/JIOT.2025.3554763. This demo isolates the adaptive parameter-selection concept.
if nargin<1 || isempty(nCalibration), nCalibration=20000; end
if nargin<2 || isempty(nTest), nTest=60000; end
if nargin<3 || isempty(makePlots), makePlots=true; end
root=fileparts(mfilename('fullpath'));
if nargin<4 || isempty(outputDir), outputDir=fullfile(root,'results'); end
validateattributes(nCalibration,{'numeric'},{'scalar','integer','>=',1000});
validateattributes(nTest,{'numeric'},{'scalar','integer','>=',100});
if ~exist(outputDir,'dir'), mkdir(outputDir); end
c.subcarriers=8; c.samples=64; c.alpha=[1 .9 .8 .7]; c.qam=[4 16];
c.pilot_observations=32; c.target_ser=.05; c.calibration_failure_probability=.01;
c.pilot_confidence_failure_probability=.01;
c.calibration_snr_db=(0:36)'; c.mean_snr_db=(0:5:30)';
c.feedback_min_db=-20; c.feedback_step_db=.25; c.feedback_levels=256;
c.calibration_seed=41001; c.test_seed=41002;
c.n_calibration=nCalibration; c.n_test=nTest;
nm=numel(c.alpha)*numel(c.qam); ng=numel(c.calibration_snr_db);
alpha=zeros(1,nm); order=alpha; loading=alpha; geometry=cell(1,numel(c.alpha));
for a=1:numel(c.alpha)
    f=exp(2i*pi*c.alpha(a)*(0:c.samples-1)'*(0:c.subcarriers-1)/c.samples)/sqrt(c.samples);
    gram=f'*f;
    [u,d]=eig((gram+gram')/2);
    geometry{a}=struct('f',f,'gram',gram,'u',u,'lambda',real(diag(d)));
    for q=1:numel(c.qam)
        k=(a-1)*numel(c.qam)+q;
        alpha(k)=c.alpha(a); order(k)=c.qam(q);
        loading(k)=c.subcarriers*log2(order(k))/(1+alpha(k)*(c.subcarriers-1));
    end
end
rng(c.calibration_seed,'twister');
uniformReal=rand(c.subcarriers,nCalibration); uniformImag=rand(c.subcarriers,nCalibration);
sampleNoise=(randn(c.samples,nCalibration)+1i*randn(c.samples,nCalibration))/sqrt(2);
pilotNoise=(randn(1,nCalibration)+1i*randn(1,nCalibration))/sqrt(2);
calSer=zeros(ng,nm); calCounts=calSer; calSE=calSer;
for a=1:numel(c.alpha)
    g=geometry{a}; noiseEigen=g.u'*(g.f'*sampleNoise);
    for q=1:numel(c.qam)
        k=(a-1)*numel(c.qam)+q;
        [symbols,indices]=qam_symbols(uniformReal,uniformImag,order(k));
        symbolEigen=g.u'*symbols;
        for j=1:ng
            variance=10^(-c.calibration_snr_db(j)/10);
            hEstimate=1+sqrt(variance/c.pilot_observations)*pilotNoise;
            soft=detect_eigen(g,symbolEigen,noiseEigen,ones(1,nCalibration),hEstimate,variance);
            error=qam_decisions(soft,order(k))~=indices;
            blockError=mean(error,1);
            calSer(j,k)=mean(blockError);
            calCounts(j,k)=sum(error(:));
            calSE(j,k)=std(blockError)/sqrt(nCalibration);
        end
        fprintf('Calibrated alpha %.1f, %d-QAM\n',alpha(k),order(k));
    end
end
epsilon=sqrt(log(ng*nm/c.calibration_failure_probability)/(2*nCalibration));
calUpper=min(1,calSer+epsilon);
threshold=inf(1,nm);
for k=1:nm
    for j=1:ng
        if all(calUpper(j:end,k)<=c.target_ser)
            threshold(k)=c.calibration_snr_db(j); break;
        end
    end
end
fprintf('Calibration SER margin %.5f; SNR thresholds:\n',epsilon);
for k=1:nm
    fprintf(' alpha %.1f, %2d-QAM: %5.1f dB, nominal loading %.4f\n',alpha(k),order(k),threshold(k),loading(k));
end
clear sampleNoise uniformReal uniformImag symbols indices symbolEigen noiseEigen;
rng(c.test_seed,'twister');
h=abs(randn(1,nTest)).*exp(2i*pi*rand(1,nTest));
pilotNoise=(randn(1,nTest)+1i*randn(1,nTest))/sqrt(2);
uniformReal=rand(c.subcarriers,nTest); uniformImag=rand(c.subcarriers,nTest);
sampleNoise=(randn(c.samples,nTest)+1i*randn(c.samples,nTest))/sqrt(2);
testSymbols=cell(1,numel(c.qam)); testIndices=testSymbols;
for q=1:numel(c.qam)
    [testSymbols{q},testIndices{q}]=qam_symbols(uniformReal,uniformImag,c.qam(q));
end
noiseEigen=cell(1,numel(c.alpha)); symbolEigen=cell(numel(c.alpha),numel(c.qam));
for a=1:numel(c.alpha)
    g=geometry{a}; noiseEigen{a}=g.u'*(g.f'*sampleNoise);
    for q=1:numel(c.qam), symbolEigen{a,q}=g.u'*testSymbols{q}; end
end
names={'OFDM: adaptive M','Fixed alpha 0.8: adaptive M','Joint alpha/M: pilot CSI','Joint alpha/M: exact selection CSI'};
allowed={find(abs(alpha-1)<1e-12),find(abs(alpha-.8)<1e-12),1:nm,1:nm};
ns=numel(c.mean_snr_db); np=numel(names);
meanLoading=zeros(ns,np); loadingSE=meanLoading; actualSer=nan(ns,np); serSE=actualSer;
outage=meanLoading; outageSE=meanLoading; correctBlockLoading=meanLoading;
counts=zeros(ns,np,nm); activeCounts=zeros(ns,np); errorCounts=activeCounts;
for j=1:ns
    variance=10^(-c.mean_snr_db(j)/10);
    % Pilot CSI and feedback: use a conservative gain estimate and a downward 8-bit SNR quantizer.
    hEstimate=h+sqrt(variance/c.pilot_observations)*pilotNoise;
    radius=sqrt(-log(c.pilot_confidence_failure_probability)*variance/c.pilot_observations);
    lowerSnr=max(abs(hEstimate)-radius,0).^2/variance;
    fedSnr=quantize_snr(lowerSnr,c);
    exactSnr=quantize_snr(abs(h).^2/variance,c);
    for p=1:np
        if p==4, feedback=exactSnr; else, feedback=fedSnr; end
        % Adaptive selection maximizes nominal loading among calibrated admissible modes.
        chosen=choose_mode(feedback,allowed{p},threshold,loading);
        active=chosen>0; blockErrors=zeros(1,nTest); nominal=zeros(1,nTest);
        for k=allowed{p}
            ids=find(chosen==k);
            counts(j,p,k)=numel(ids);
            if isempty(ids), continue; end
            a=ceil(k/numel(c.qam)); q=mod(k-1,numel(c.qam))+1;
            soft=detect_eigen(geometry{a},symbolEigen{a,q}(:,ids),noiseEigen{a}(:,ids),h(ids),hEstimate(ids),variance);
            error=qam_decisions(soft,order(k))~=testIndices{q}(:,ids);
            blockErrors(ids)=sum(error,1);
            nominal(ids)=loading(k);
        end
        activeCounts(j,p)=sum(active); errorCounts(j,p)=sum(blockErrors);
        meanLoading(j,p)=mean(nominal); loadingSE(j,p)=std(nominal)/sqrt(nTest);
        correctBlockLoading(j,p)=mean(nominal.*(blockErrors==0));
        outage(j,p)=1-mean(active); outageSE(j,p)=std(double(~active))/sqrt(nTest);
        if any(active)
            actualSer(j,p)=sum(blockErrors)/(c.subcarriers*sum(active));
            residual=blockErrors/c.subcarriers-actualSer(j,p)*double(active);
            serSE(j,p)=std(residual)/sqrt(nTest)/mean(active);
        end
    end
    fprintf('Mean SNR %2g dB: nominal loading [%6.3f %6.3f %6.3f %6.3f], pilot-joint SER %.5f\n',c.mean_snr_db(j),meanLoading(j,:),actualSer(j,3));
end
out.config=c;
out.modes=struct('alpha',alpha,'order',order,'nominal_loading',loading,'snr_threshold_db',threshold);
out.calibration=struct('snr_db',c.calibration_snr_db,'ser',calSer,'error_counts',calCounts,'standard_error',calSE,'hoeffding_margin',epsilon,'ser_upper_bound',calUpper);
out.fading=struct('mean_snr_db',c.mean_snr_db,'scheme_names',{names},'mean_nominal_loading',meanLoading,'loading_standard_error',loadingSE,'ser',actualSer,'ser_standard_error',serSE,'outage',outage,'outage_standard_error',outageSE,'mode_counts',counts,'active_blocks',activeCounts,'symbol_errors',errorCounts,'correct_block_loading',correctBlockLoading);
out.sample_channel_power=mean(abs(h).^2);
out.gram_identity_error=max(max(abs(geometry{1}.gram-eye(c.subcarriers))));
out.noise_convention='Independent sample noise CN(0,N0); Es=1 per QAM symbol. Matched-filter noise retains F''F covariance.';
save(fullfile(outputDir,'adaptive_sefdm_results.mat'),'out','-v7');
write_tables(out,outputDir);
fixture.h=h(1:16); fixture.pilot_noise=pilotNoise(1:16);
fixture.sample_noise=sampleNoise(:,1:16); fixture.uniform_real=uniformReal(:,1:16); fixture.uniform_imag=uniformImag(:,1:16);
fixture.snr_db=[0 10 20 30]; fixture.soft=zeros(c.subcarriers,16,4,nm);
for j=1:4
    variance=10^(-fixture.snr_db(j)/10);
    he=fixture.h+sqrt(variance/c.pilot_observations)*fixture.pilot_noise;
    for k=1:nm
        a=ceil(k/numel(c.qam)); q=mod(k-1,numel(c.qam))+1;
        fixture.soft(:,:,j,k)=detect_eigen(geometry{a},symbolEigen{a,q}(:,1:16),noiseEigen{a}(:,1:16),fixture.h,he,variance);
    end
end
save(fullfile(outputDir,'detector_fixtures.mat'),'fixture','-v7');
if makePlots, plot_adaptive_sefdm(out,outputDir); end
end

function soft=detect_eigen(g,symbolEigen,noiseEigen,h,hEstimate,variance)
z=bsxfun(@times,g.lambda,bsxfun(@times,symbolEigen,h))+sqrt(variance)*noiseEigen;
denominator=bsxfun(@times,g.lambda,abs(hEstimate).^2)+variance;
filter=bsxfun(@rdivide,conj(hEstimate),denominator);
raw=g.u*(filter.*z);
response=(abs(g.u).^2)*(bsxfun(@times,g.lambda,abs(hEstimate).^2)./denominator);
soft=raw./max(response,realmin);
end

function [symbols,indices]=qam_symbols(u,v,m)
q=sqrt(m); ar=min(q-1,floor(q*u)); ai=min(q-1,floor(q*v));
symbols=((2*ar-q+1)+1i*(2*ai-q+1))/sqrt(2*(m-1)/3);
indices=ar+q*ai;
end

function indices=qam_decisions(symbols,m)
q=sqrt(m); scale=sqrt(2*(m-1)/3);
ar=min(q-1,max(0,round((real(symbols)*scale+q-1)/2)));
ai=min(q-1,max(0,round((imag(symbols)*scale+q-1)/2)));
indices=ar+q*ai;
end

function result=quantize_snr(snr,c)
db=10*log10(max(snr,realmin));
indices=floor((db-c.feedback_min_db)/c.feedback_step_db);
indices=max(0,min(c.feedback_levels-1,indices));
result=c.feedback_min_db+c.feedback_step_db*indices;
end

function chosen=choose_mode(snrDb,allowed,threshold,loading)
chosen=zeros(size(snrDb));
[~,rank]=sort(loading(allowed),'descend');
for k=allowed(rank)
    ids=chosen==0 & snrDb>=threshold(k);
    chosen(ids)=k;
end
end

function write_tables(out,outputDir)
c=out.config; m=out.modes; d=out.fading; a=out.calibration;
fid=fopen(fullfile(outputDir,'calibration.csv'),'w');
fprintf(fid,'snr_db,alpha,qam_order,ser,symbol_errors,ser_upper_bound,threshold_db,nominal_loading\n');
for k=1:numel(m.alpha)
    for j=1:numel(a.snr_db)
        fprintf(fid,'%g,%g,%d,%.15g,%d,%.15g,%g,%.15g\n',a.snr_db(j),m.alpha(k),m.order(k),a.ser(j,k),a.error_counts(j,k),a.ser_upper_bound(j,k),m.snr_threshold_db(k),m.nominal_loading(k));
    end
end
fclose(fid);
fid=fopen(fullfile(outputDir,'fading_results.csv'),'w');
fprintf(fid,'mean_snr_db,scheme,nominal_loading,loading_standard_error,ser,ser_standard_error,outage,active_blocks,symbol_errors,correct_block_loading\n');
for j=1:numel(c.mean_snr_db)
    for p=1:numel(d.scheme_names)
        fprintf(fid,'%g,%s,%.15g,%.15g,%.15g,%.15g,%.15g,%d,%d,%.15g\n',c.mean_snr_db(j),d.scheme_names{p},d.mean_nominal_loading(j,p),d.loading_standard_error(j,p),d.ser(j,p),d.ser_standard_error(j,p),d.outage(j,p),d.active_blocks(j,p),d.symbol_errors(j,p),d.correct_block_loading(j,p));
    end
end
fclose(fid);
end
