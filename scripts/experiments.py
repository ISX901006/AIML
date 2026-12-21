"""Run every classic-dataset experiment and write data/cases.json. Usage: python scripts/experiments.py"""
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'data'/'cases.json'
import numpy as np,json,warnings,sklearn;warnings.filterwarnings('ignore')
from sklearn import datasets as ds
from sklearn.pipeline import make_pipeline as mp
from sklearn.preprocessing import StandardScaler as SS
from sklearn.model_selection import *
from sklearn.linear_model import *
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.ensemble import *
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import *
from scipy.optimize import minimize
O={};R=lambda a,n=3:np.round(np.asarray(a,float),n).tolist()
print('sklearn',sklearn.__version__)
iris=ds.load_iris();bc=ds.load_breast_cancer();dg=ds.load_digits();wine=ds.load_wine();db=ds.load_diabetes(scaled=False)
sk=lambda s=0,k=10:StratifiedKFold(k,shuffle=True,random_state=s)
# PCA
p=PCA().fit(iris.data);Z=p.transform(iris.data);O['pca']={'p':R(Z[:,:2],2),'y':iris.target.tolist()};print('pca',p.explained_variance_ratio_.round(3),p.components_[0].round(2))
# Anscombe III
x=np.array([10,8,13,9,11,14,6,4,12,7,5.]);y=np.array([7.46,6.77,12.74,7.11,7.81,8.84,6.08,5.39,8.15,6.42,5.73])
X=np.c_[np.ones(11),x];ols=np.linalg.lstsq(X,y,rcond=None)[0];hu=HuberRegressor(alpha=0,epsilon=1.35,max_iter=1000).fit(x[:,None],y);lad=QuantileRegressor(alpha=0,quantile=.5).fit(x[:,None],y)
O['ans']={'p':R(np.c_[x,y],2),'ols':R(ols),'hub':R([hu.intercept_,hu.coef_[0]]),'lad':R([lad.intercept_,lad.coef_[0]])};print('ans',O['ans'])
# breast cancer: y=1 malignant
Xb,yb=bc.data,1-bc.target;lr=mp(SS(),LogisticRegression());pb=cross_val_predict(lr,Xb,yb,cv=sk(),method='predict_proba')[:,1]
ts=np.r_[.005,.01,np.arange(.02,1,.02),.99];fn=np.array([((pb<t)&(yb==1)).sum() for t in ts]);fp=np.array([((pb>=t)&(yb==0)).sum() for t in ts]);O['cost']={'t':R(ts),'fn':fn.tolist(),'fp':fp.tolist()}
for c in[1,5,20]:C=c*fn+fp;print('cost',c,ts[C.argmin()],C.min(),'at .5',C[np.argmin(abs(ts-.5))],'fn,fp',fn[C.argmin()],fp[C.argmin()],'tau',1/(1+c))
i=np.argmin(abs(ts-.5));print('.5 fn fp',fn[i],fp[i],yb.sum(),len(yb))
roc={};
for n,m in[('logistic',lr),('knn',mp(SS(),KNN(5))),('tree',DT(max_depth=3,random_state=0)),('one',mp(SS(),LogisticRegression()))]:
    A=Xb if n!='one' else Xb[:,[4]];q=cross_val_predict(m,A,yb,cv=sk(),method='predict_proba')[:,1];f,t,_=roc_curve(yb,q);roc[n]={'p':R(np.c_[f,t]),'auc':round(roc_auc_score(yb,q),3),'acc':round(((q>=.5)==yb).mean(),3)};print(n,roc[n]['auc'],roc[n]['acc'],len(f))
O['roc']=roc
# validation curve digits SVM gamma
gs=np.logspace(-6,-1,11);a,b=validation_curve(SVC(),dg.data,dg.target,param_name='gamma',param_range=gs,cv=5);O['val']={'g':R(np.log10(gs),2),'tr':R(a.mean(1)),'va':R(b.mean(1))};print('val',O['val'])
# knn wine
K=list(range(1,42,2));w=[[cross_val_score(m(k),wine.data,wine.target,cv=RepeatedStratifiedKFold(n_splits=10,n_repeats=5,random_state=0)).mean() for k in K] for m in(lambda k:KNN(k),lambda k:mp(SS(),KNN(k)))];O['knn']={'k':K,'raw':R(w[0]),'std':R(w[1])};print('knn',max(w[0]),max(w[1]),K[int(np.argmax(w[1]))],w[0][2],w[1][2], 'proline sd',wine.data.std(0).round(2))
# split variability diabetes
Xd,yd=db.data,db.target;s=[mp(SS(),LinearRegression()).fit(Xd[a],yd[a]).score(Xd[b],yd[b]) for a,b in ShuffleSplit(40,test_size=.2,random_state=0).split(Xd)];cv=[cross_val_score(LinearRegression(),Xd,yd,cv=KFold(10,shuffle=True,random_state=r)).mean() for r in range(40)];O['cv']={'one':R(s),'cv':R(cv)};print('cv',min(s),max(s),np.std(s),min(cv),max(cv),np.std(cv))
# learning curve digits
ms=[20,40,80,150,300,600,1000,1400];tr,te=[],[]
for m in ms:
    a,b=[],[]
    for r in range(12):
        A,B,c,d=train_test_split(dg.data/16,dg.target,train_size=m,test_size=397,random_state=r,stratify=dg.target);M=LogisticRegression(C=1,max_iter=2000).fit(A,c);a.append(1-M.score(A,c));b.append(1-M.score(B,d))
    tr.append(np.mean(a));te.append(np.mean(b))
O['lc']={'m':ms,'tr':R(tr,4),'te':R(te,4)};print('lc',O['lc'])
# OLS diabetes
bm=Xd[:,2];c=np.polyfit(bm,yd,1);full=LinearRegression().fit(Xd,yd);print('ols bmi',c,np.corrcoef(bm,yd)[0,1]**2,'full',full.score(Xd,yd));O['ols']={'p':R(np.c_[bm,yd],1),'c':R(c,3)}
# lasso path
Xs=SS().fit_transform(Xd);yc=yd-yd.mean();L=np.logspace(1.95,-1,60);cp=np.array([Lasso(alpha=l/2,fit_intercept=False,max_iter=100000).fit(Xs,yc).coef_ for l in L]);lcv=LassoCV(cv=10,random_state=0).fit(Xs,yc);print('lasso order',[(db.feature_names[j],round(L[np.argmax(cp[:,j]!=0)],1)) for j in range(10)],'cv alpha',lcv.alpha_*2,(lcv.coef_!=0).sum(),'lmax',2*abs(Xs.T@yc/442).max());O['lasso']={'l':R(np.log10(L)),'c':R(cp.T,2),'n':list(db.feature_names),'cv':round(float(np.log10(2*lcv.alpha_)),3)}
# co2 KRR
import statsmodels.api as sm
co=sm.datasets.co2.load_pandas().data.co2.resample('MS').mean().interpolate();t=co.index.year+(co.index.month-.5)/12;t=np.array(t);v=co.values;msk=(t>=1975)&(t<1995);tt,vv=t[msk],v[msk];tst=(t>=1995)&(t<2001);mu=vv.mean();g=np.arange(1975,2001,.1);co2={'p':R(np.c_[tt,vv],2),'q':R(np.c_[t[tst],v[tst]],2),'g':R(g,1)}
for n,sg,lam in[('wide',8,1e-3),('mid',.35,1e-3)]:
    k=lambda a,b:np.exp(-(a[:,None]-b[None])**2/2/sg**2);al=np.linalg.solve(k(tt,tt)+len(tt)*lam*np.eye(len(tt)),vv-mu);co2[n]=R(k(g,tt)@al+mu,2);print('co2',n,np.sqrt(((k(tt,tt)@al+mu-vv)**2).mean()),np.sqrt(((k(t[tst],tt)@al+mu-v[tst])**2).mean()))
O['co2']=co2
# GD bc raw vs std
def gd(X,y,n=200):
    X=np.c_[np.ones(len(X)),X];b=np.linalg.eigvalsh(X.T@X/len(X));w=np.zeros(X.shape[1]);o=[]
    for _ in range(n+1):
        z=X@w;o.append(np.mean(np.logaddexp(0,z)-y*z));w-=4/b[-1]*X.T@(1/(1+np.exp(-z))-y)/len(X)
    return o,b[-1]/b[0]
a,k1=gd(Xb,yb);b_,k2=gd(SS().fit_transform(Xb),yb);O['gd']={'raw':R(a[::4],4),'std':R(b_[::4],4)};print('gd',k1,k2,a[-1],b_[-1],a[20],b_[20])
# SGD digits softmax
def sgd(bs,lr,ep=20):
    X=np.c_[np.ones(1797),dg.data/16];Y=np.eye(10)[dg.target];W=np.zeros((65,10));r=np.random.default_rng(0);o=[]
    def loss():
        Z=X@W;Z-=Z.max(1,keepdims=1);return float(np.mean(np.log(np.exp(Z).sum(1))-(Z*Y).sum(1)))
    o.append(loss())
    for _ in range(ep):
        I=r.permutation(1797)
        for i in range(0,1797,bs):
            q=I[i:i+bs];Z=X[q]@W;Z-=Z.max(1,keepdims=1);P=np.exp(Z);P/=P.sum(1,keepdims=1);W-=lr*X[q].T@(P-Y[q])/len(q)
        o.append(loss())
    return o
O['sgd']={str(b):R(sgd(b,.1),4) for b in(1797,128,16)};print('sgd',{k:(v[1],v[-1]) for k,v in O['sgd'].items()})
# surrogates on bc
Xs2=SS().fit_transform(Xb);sg=2*yb-1
def fit(phi,dphi,X,y,l=1e-2):
    X=np.c_[X,np.ones(len(X))]
    f=lambda w:(phi(y*(X@w)).mean()+l*(w[:-1]**2).sum(),(X*(dphi(y*(X@w))*y)[:,None]).mean(0)+2*l*np.r_[w[:-1],0]);return minimize(f,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B').x
su={}
for n,ph,dp in[('平方',lambda u:(1-u)**2,lambda u:-2*(1-u)),('hinge',lambda u:np.maximum(0,1-u),lambda u:-1.*(u<1)),('logistic',lambda u:np.logaddexp(0,-u),lambda u:-1/(1+np.exp(np.clip(u,-500,500)))),('exponential',lambda u:np.exp(np.clip(-u,None,50)),lambda u:-np.exp(np.clip(-u,None,50)))]:
    e=[]
    for a,b in RepeatedStratifiedKFold(n_splits=10,n_repeats=3,random_state=0).split(Xb,yb):
        S=SS().fit(Xb[a]);w=fit(ph,dp,S.transform(Xb[a]),sg[a]);e.append(((S.transform(Xb[b])@w[:-1]+w[-1]>=0)!=(sg[b]>0)).mean())
    su[n]=round(float(np.mean(e)),4)
O['sur']=su;print(su)
# SVM iris petal vers/virg
I=iris.target>0;P=iris.data[I][:,2:];yy=np.where(iris.target[I]==2,1,-1);sv={}
for C in(.1,100):
    m=SVC(kernel='linear',C=C).fit(P,yy);sv[str(C)]={'w':R(m.coef_[0]),'b':round(m.intercept_[0],3),'sv':m.support_.tolist(),'acc':round(m.score(P,yy),3)};print('svm',C,m.coef_,m.intercept_,len(m.support_),m.score(P,yy),1/np.linalg.norm(m.coef_))
O['svm']={'p':R(P,1),'y':yy.tolist(),'m':sv}
# tree iris petal
t_=DT(max_depth=2,random_state=0).fit(iris.data[:,2:],iris.target);from sklearn.tree import export_text;print(export_text(t_),t_.score(iris.data[:,2:],iris.target),cross_val_score(DT(max_depth=2,random_state=0),iris.data[:,2:],iris.target,cv=sk()).mean());O['iris']={'p':R(iris.data[:,2:],1),'y':iris.target.tolist()}
# ensembles
N=[1,2,3,5,8,12,20,30,50,80,120,200];E={k:np.zeros(len(N)) for k in('bag','rf','ada')};tree=0;rs=8
for r in range(rs):
    A,B,c,d=train_test_split(Xb,yb,test_size=.3,random_state=r,stratify=yb);tree+=1-DT(random_state=r).fit(A,c).score(B,d)
    fr=RandomForestClassifier(200,random_state=r,n_jobs=2).fit(A,c);bg=RandomForestClassifier(200,max_features=None,random_state=r,n_jobs=2).fit(A,c);ad=AdaBoostClassifier(n_estimators=200,random_state=r).fit(A,c)
    for k,M in(('rf',fr),('bag',bg)):
        cu=np.cumsum([e.predict_proba(B)[:,1] for e in M.estimators_],0)
        for j,n in enumerate(N):E[k][j]+=((cu[n-1]/n>=.5)!=d).mean()
    sp=list(ad.staged_predict(B))
    for j,n in enumerate(N):E['ada'][j]+=(sp[min(n,len(sp))-1]!=d).mean()
O['ens']={'n':N,'tree':round(tree/rs,4),**{k:R(v/rs,4) for k,v in E.items()}};print('ens',O['ens'])
# xgb diabetes
import xgboost as xgb
A,B,c,d=train_test_split(Xd,yd,test_size=.3,random_state=1);X_={}
for eta in(.3,.03):
    ev={};xgb.train({'eta':eta,'max_depth':3,'lambda':1,'seed':0},xgb.DMatrix(A,c),300,evals=[(xgb.DMatrix(A,c),'tr'),(xgb.DMatrix(B,d),'va')],evals_result=ev,verbose_eval=False);X_[str(eta)]={k:R(ev[k]['rmse'][::4],2) for k in ev};q=ev['va']['rmse'];print('xgb',eta,int(np.argmin(q))+1,min(q),q[-1],ev['tr']['rmse'][-1])
print('base',np.sqrt(((d-c.mean())**2).mean()));O['xgb']=X_
# digits softmax confusion
pr=cross_val_predict(mp(SS(),LogisticRegression(max_iter=2000)),dg.data,dg.target,cv=sk());cm=confusion_matrix(dg.target,pr);O['conf']=cm.tolist();print(cm,(pr==dg.target).mean());W=LogisticRegression(C=.05,max_iter=5000).fit(dg.data/16,dg.target).coef_;O['w']=R(W,2)
from sklearn.multiclass import *;from sklearn.svm import LinearSVC
for n,m in(('ova',OneVsRestClassifier(SVC(kernel='linear'))),('ovo',OneVsOneClassifier(SVC(kernel='linear'))),('ecoc',OutputCodeClassifier(SVC(kernel='linear'),code_size=2,random_state=0))):print(n,cross_val_score(m,dg.data,dg.target,cv=sk(k=5)).mean())
# challenger
T=np.array([53,57,58,63,66,67,67,67,68,69,70,70,70,70,72,73,75,75,76,76,78,79,81.]);F=np.array([1,1,1,1,0,0,0,0,0,0,0,0,1,1,0,0,0,1,0,0,0,0,0]);m=LogisticRegression(C=np.inf,tol=1e-10,max_iter=10000).fit(T[:,None],F);print('chal',m.intercept_,m.coef_,m.predict_proba([[31],[53],[65],[75]])[:,1]);O['chal']={'p':np.c_[T,F].astype(int).tolist(),'b':[round(m.intercept_[0],3),round(m.coef_[0,0],4)]}
# LDA wine
Wz=SS().fit_transform(wine.data);O['lda']={'pca':R(PCA(2).fit_transform(Wz),2),'lda':R(LDA(n_components=2).fit_transform(Wz,wine.target),2),'y':wine.target.tolist()}
for n,m in(('lda',LDA()),('nb',GaussianNB()),('lr',mp(SS(),LogisticRegression()))):print(n,cross_val_score(m,wine.data,wine.target,cv=sk()).mean())
# calibration digits 8
y8=(dg.target==8).astype(int);cal={}
for n,m in(('nb',GaussianNB()),('lr',mp(SS(),LogisticRegression(max_iter=2000)))):
    q=cross_val_predict(m,dg.data,y8,cv=sk(),method='predict_proba')[:,1];bn=np.clip((q*5).astype(int),0,4);cal[n]=[[round(q[bn==i].mean(),3),round(y8[bn==i].mean(),3),int((bn==i).sum())] for i in range(5) if (bn==i).sum()];print('cal',n,cal[n],'brier',brier_score_loss(y8,q),'auc',roc_auc_score(y8,q),'ap',average_precision_score(y8,q),'acc',((q>.5)==y8).mean())
O['cal']=cal;print('base8',y8.mean())
# optimisers MLP digits
from sklearn.neural_network import MLPClassifier as MLP;op={}
for n,kw in(('SGD',dict(solver='sgd',momentum=0,learning_rate_init=.01)),('Momentum',dict(solver='sgd',momentum=.9,nesterovs_momentum=False,learning_rate_init=.01)),('Adam',dict(solver='adam',learning_rate_init=.001))):
    m=MLP((64,),batch_size=64,max_iter=40,random_state=0,tol=0,n_iter_no_change=1000,**kw).fit(dg.data/16,dg.target);op[n]=R(m.loss_curve_,4);print(n,m.loss_curve_[0],m.loss_curve_[9],m.loss_curve_[-1])
O['opt']=op
# shap diabetes
g=xgb.train({'eta':.05,'max_depth':3},xgb.DMatrix(Xd,yd),80);ct=g.predict(xgb.DMatrix(Xd),pred_contribs=True);ms_=abs(ct[:,:-1]).mean(0);o=ms_.argsort()[::-1];O['shap']={'n':[db.feature_names[i] for i in o],'v':R(ms_[o],2)};print(O['shap']);i=int(ct[:,:-1].sum(1).argmax());O['shap']['one']={'base':round(float(ct[i,-1]),1),'c':R(ct[i,o],1),'x':R(Xd[i,o],1),'y':float(yd[i])};print(O['shap']['one'],ct[i].sum())
# double descent digits random features
n=300;Ds=[10,30,60,100,150,200,240,270,290,300,310,330,360,420,520,700,1000,1600,3000];er=np.zeros((2,len(Ds)));rp=6
for r in range(rp):
    A,B,c,d=train_test_split(dg.data/16,dg.target,train_size=n,random_state=r,stratify=dg.target);g_=np.random.default_rng(r);Y=np.eye(10)[c]
    for j,D in enumerate(Ds):
        V=g_.normal(size=(64,D));f=lambda X:np.maximum(0,(X-.3)@V);Fa=f(A);Wt=np.linalg.lstsq(Fa,Y,rcond=1e-10)[0];er[0,j]+=(f(B)@Wt).argmax(1).__ne__(d).mean();er[1,j]+=((Fa@Wt).argmax(1)!=c).mean()
O['dd']={'D':Ds,'te':R(er[0]/rp,4),'tr':R(er[1]/rp,4)};print('dd',O['dd'])
OUT.write_text(json.dumps(O,ensure_ascii=False,separators=(',',':')),encoding='utf-8');print(OUT,OUT.stat().st_size)
