function plot_adaptive_sefdm(out,outputDir)
% Inspired by M. Ahmad, M. S. Sarwar, and S. Y. Shin, "Deep-Learning-Assisted
% Channel Estimation for Adaptive Parameter Selection in mMIMO-SEFDM," IEEE IoT J., 2025.
% DOI: 10.1109/JIOT.2025.3554763. This demo isolates the adaptive parameter-selection concept.
if nargin<2, outputDir=pwd; end
if ~exist(outputDir,'dir'), mkdir(outputDir); end
c=out.config; m=out.modes; a=out.calibration; d=out.fading;
colors=[.20 .35 .64;.03 .49 .55;.86 .56 .11;.66 .31 .46];
markers={'o','s','d','^'};
f=figure('Color','w','Position',[100 100 1150 500]);
for q=1:numel(c.qam)
    subplot(1,2,q); hold on;
    for ai=1:numel(c.alpha)
        k=(ai-1)*numel(c.qam)+q;
        keep=a.error_counts(:,k)>=20;
        semilogy(a.snr_db(keep),a.ser(keep,k),'Color',colors(ai,:),'Marker',markers{ai},'MarkerSize',8,'LineWidth',1.5,'DisplayName',sprintf('alpha = %.1f',m.alpha(k)));
    end
    yline(c.target_ser,'--','SER target = 0.05','HandleVisibility','off');
    set(gca,'YScale','log'); grid on; xlim([0 36]); ylim([1e-4 1]);
    xlabel('Received Es/N0 (dB)'); ylabel('Symbol error rate');
    title(sprintf('%d-QAM',c.qam(q))); legend('Location','northeast');
end
sgtitle('Compression and ICI: same energy, pilots, and LMMSE detector');
savefig(f,fullfile(outputDir,'paper4_compression_ser.fig'));
print(f,fullfile(outputDir,'paper4_compression_ser.png'),'-dpng','-r200');
print(f,fullfile(outputDir,'paper4_compression_ser.pdf'),'-dpdf','-bestfit');
f=figure('Color','w','Position',[100 100 1150 500]);
for p=1:numel(d.scheme_names)
    style='-'; if p==4, style='--'; end
    subplot(1,2,1); hold on;
    plot(d.mean_snr_db,d.mean_nominal_loading(:,p),'Color',colors(p,:),'Marker',markers{p},'MarkerSize',8,'LineWidth',1.5,'LineStyle',style,'DisplayName',d.scheme_names{p});
    subplot(1,2,2); hold on;
    plot(d.mean_snr_db,d.ser(:,p),'Color',colors(p,:),'Marker',markers{p},'MarkerSize',8,'LineWidth',1.5,'LineStyle',style,'DisplayName',d.scheme_names{p});
end
subplot(1,2,1); grid on;
xlabel('Mean Es/N0 (dB)'); ylabel('Mean nominal data loading (bits/s/Hz)');
title('Outages contribute zero loading'); legend('Location','northwest','FontSize',8);
subplot(1,2,2); grid on; ylim([0 .055]);
yline(c.target_ser,':','SER target = 0.05','HandleVisibility','off');
xlabel('Mean Es/N0 (dB)'); ylabel('SER among transmitted symbols');
title('Held-out reliability check');
sgtitle('Adaptive compression/modulation; nominal allocation bandwidth, overhead excluded');
savefig(f,fullfile(outputDir,'paper4_adaptive_loading.fig'));
print(f,fullfile(outputDir,'paper4_adaptive_loading.png'),'-dpng','-r200');
print(f,fullfile(outputDir,'paper4_adaptive_loading.pdf'),'-dpdf','-bestfit');
end
