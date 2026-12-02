clear all, close all,
rng(1);

imdata = imread('118035.jpg');

% AI-assisted adaptation: downsample image
imdata = imdata(1:3:end,1:3:end,:);

figure(1),
imshow(imdata),
title('Original Color Image (Downsampled)'),

[R,C,D] = size(imdata);
N = R*C;

R
C
D
N


imdata = double(imdata);

rowIndices = [1:R]'*ones(1,C);
colIndices = ones(R,1)*[1:C];

features = [rowIndices(:)';colIndices(:)'];

for d = 1:D
    imdatad = imdata(:,:,d);
    features = [features;imdatad(:)'];
end

size(features)

% AI-assisted adaptation: normalize each feature

for d = 1:size(features,1)
    features(d,:) = (features(d,:)-min(features(d,:)))...
        /(max(features(d,:))-min(features(d,:)));
end

min(features,[],2)
max(features,[],2)


K = 10;
MList = 1:15;

cv = cvpartition(N,'KFold',K);

logLikelihood = zeros(1,length(MList));

% AI-assisted 
% Using MATLAB's built-in EM implementation

options = statset('MaxIter',500);

for MCounter = 1:length(MList)
    M = MList(MCounter);

    for k = 1:K

        xTrain = features(:,training(cv,k));
        xValidate = features(:,test(cv,k));

        GMM = fitgmdist(xTrain',M,...
            'RegularizationValue',1e-5,...
            'Options',options);

        likelihood = pdf(GMM,xValidate');

        LL(k) = mean(log(max(likelihood,realmin)));
    end

    logLikelihood(MCounter) = mean(LL);

    fprintf('M = %d, Log-Likelihood = %.4f\n',...
        M,logLikelihood(MCounter));
end

logLikelihood


[bestLL,indBestM] = max(logLikelihood);

MBest = MList(indBestM)
bestLL

figure(2),
plot(MList,logLikelihood,'bo-'), hold on,
plot(MBest,bestLL,'rp',...
    'MarkerSize',12,'MarkerFaceColor','r'),
xlabel('Number of Gaussian Components'),
ylabel('Average Validation Log-Likelihood'),
title('GMM Cross-Validation Results'),
grid on,

% AI-assisted 

GMMFinal = fitgmdist(features',MBest,...
    'RegularizationValue',1e-5,...
    'Options',options);
posteriorProb = posterior(GMMFinal,features');

[~,labels] = max(posteriorProb,[],2);

size(labels)

GMMFinal.Converged

segmentedImage = reshape(labels,R,C);

segmentedImage = (segmentedImage-1)/(MBest-1);


figure(3),

subplot(1,2,1),
imshow(uint8(imdata)),
title('Original Color Image'),

subplot(1,2,2),
imshow(segmentedImage),
title('GMM Segmentation (15 Components)'),
