
close all, clear all,
rng(1);
N = 1000; n = 2; K = 10;
p = [0.5,0.5];

label = rand(1,N) >= p(1);
l = 2*(label-0.5);

Nc = [length(find(label==0)),length(find(label==1))];
x = zeros(n,N);

r = [2,4];
sigma = 1;

for lbl = 0:1
    theta = -pi + 2*pi*rand(1,Nc(lbl+1));
    x(:,label==lbl) = r(lbl+1)*[cos(theta);sin(theta)] ...
        + sigma*randn(n,Nc(lbl+1));
end

figure(1),
plot(x(1,l==-1),x(2,l==-1),'b.'), hold on,
plot(x(1,l==1),x(2,l==1),'r.'), axis equal,
xlabel('x1'), ylabel('x2'),
title('Training Data (N = 1000)'),
legend('Class -1','Class +1'),

% AI-assisted

NTest = 10000;

labelTest = rand(1,NTest) >= p(1);
lTest = 2*(labelTest-0.5);

NcTest = [length(find(labelTest==0)),length(find(labelTest==1))];
xTest = zeros(n,NTest);

for lbl = 0:1
    theta = -pi + 2*pi*rand(1,NcTest(lbl+1));
    xTest(:,labelTest==lbl) = r(lbl+1)*[cos(theta);sin(theta)] ...
        + sigma*randn(n,NcTest(lbl+1));
end


dummy = ceil(linspace(0,N,K+1));

for k = 1:K
    indPartitionLimits(k,:) = [dummy(k)+1,dummy(k+1)];
end

% AI-assisted 
CList = 10.^linspace(-1,3,5);
sigmaList = 10.^linspace(-1,1,5);

indPartitionLimits


for sigmaCounter = 1:length(sigmaList)
    [sigmaCounter,length(sigmaList)],
    sigma = sigmaList(sigmaCounter);

    for CCounter = 1:length(CList)
        C = CList(CCounter);

        for k = 1:K
            indValidate = [indPartitionLimits(k,1):indPartitionLimits(k,2)];
            xValidate = x(:,indValidate);
            lValidate = l(indValidate);

            if k == 1
                indTrain = [indPartitionLimits(k,2)+1:N];
            elseif k == K
                indTrain = [1:indPartitionLimits(k,1)-1];
            else
                indTrain = [1:indPartitionLimits(k,1)-1,indPartitionLimits(k,2)+1:N];
            end

            xTrain = x(:,indTrain);
            lTrain = l(indTrain);

            SVMk = fitcsvm(xTrain',lTrain,'BoxConstraint',C,...
                'KernelFunction','gaussian','KernelScale',sigma);

            dValidate = SVMk.predict(xValidate')';
            indCORRECT = find(lValidate.*dValidate == 1);
            Ncorrect(k) = length(indCORRECT);
        end

        PCorrect(CCounter,sigmaCounter) = sum(Ncorrect)/N;
    end
end

PCorrect


figure(2),
contour(log10(CList),log10(sigmaList),PCorrect',20);
xlabel('log_{10} C'), ylabel('log_{10} sigma'),
title('Gaussian-SVM Cross-Val Accuracy Estimate'),
axis equal,
colorbar,

[dummy,indi] = max(PCorrect(:));
[indBestC,indBestSigma] = ind2sub(size(PCorrect),indi);

CBest = CList(indBestC)
sigmaBest = sigmaList(indBestSigma)

% AI-assisted
pValidationError = 1-dummy

hold on,
plot(log10(CBest),log10(sigmaBest),'rp',...
    'MarkerSize',12,'MarkerFaceColor','r'),


SVM = fitcsvm(x',l,'BoxConstraint',CBest,...
    'KernelFunction','gaussian','KernelScale',sigmaBest);

% AI-assisted 

dTest = SVM.predict(xTest')';

indCORRECT = find(lTest.*dTest == 1);

pErrorSVM = 1-length(indCORRECT)/NTest

% AI-assisted

figure(3),
plot(xTest(1,lTest==-1),xTest(2,lTest==-1),'b.'), hold on,
plot(xTest(1,lTest==1),xTest(2,lTest==1),'r.'),

[x1,x2] = meshgrid(-8:0.05:8,-8:0.05:8);

[~,score] = SVM.predict([x1(:),x2(:)]);

contour(x1,x2,reshape(score(:,2),size(x1)),...
    [0,0],'k','LineWidth',2);

axis equal,
xlabel('x1'), ylabel('x2'),
title('SVM Classification Boundary'),
legend('Class -1','Class +1','Decision Boundary'),


MList = [1,2,3,5,10,20];
PCorrectMLP = zeros(1,length(MList));


for MCounter = 1:length(MList)
    M = MList(MCounter);

    for k = 1:K
        indValidate = indPartitionLimits(k,1):indPartitionLimits(k,2);
        indTrain = setdiff(1:N,indValidate);

        xValidate = x(:,indValidate);
        lValidate = l(indValidate);

        xTrain = x(:,indTrain);
        lTrain = l(indTrain);

        MLPk = fitcnet(xTrain',lTrain',...
            'LayerSizes',M,'Activations','sigmoid');

        dValidate = MLPk.predict(xValidate')';

        indCORRECT = find(lValidate.*dValidate == 1);
        Ncorrect(k) = length(indCORRECT);
    end

    PCorrectMLP(MCounter) = sum(Ncorrect)/N;
end

PCorrectMLP

% AI-assisted 
[bestAccuracy,indBestM] = max(PCorrectMLP);

MBest = MList(indBestM)
pValidationErrorMLP = 1-bestAccuracy

figure(4),
plot(MList,PCorrectMLP,'bo-'), hold on,
plot(MBest,bestAccuracy,'rp',...
    'MarkerSize',12,'MarkerFaceColor','r'),
xlabel('Number of Hidden Perceptrons'),
ylabel('Cross-Validation Accuracy'),
title('MLP Cross-Validation Accuracy Estimate'),
grid on,

MLP = fitcnet(x',l',...
    'LayerSizes',MBest,'Activations','sigmoid');


dTestMLP = MLP.predict(xTest')';

indCORRECT = find(lTest.*dTestMLP == 1);

pErrorMLP = 1-length(indCORRECT)/NTest

% AI-assisted 

figure(5),
plot(xTest(1,lTest==-1),xTest(2,lTest==-1),'b.'), hold on,
plot(xTest(1,lTest==1),xTest(2,lTest==1),'r.'),

[~,scoreMLP] = MLP.predict([x1(:),x2(:)]);

contour(x1,x2,reshape(scoreMLP(:,2),size(x1)),...
    [0.5,0.5],'k','LineWidth',2);

axis equal,
xlabel('x1'), ylabel('x2'),
title('MLP Classification Boundary'),
legend('Class -1','Class +1','Decision Boundary'),

Classifier = {'SVM';'MLP'};

ValidationError = [pValidationError;pValidationErrorMLP];

TestingError = [pErrorSVM;pErrorMLP];

TestingAccuracy = 1-TestingError;

Results = table(Classifier,ValidationError,...
    TestingError,TestingAccuracy)