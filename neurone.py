#but : coder un neurone artificiel 
import numpy as np 
import matplotlib.pyplot as plt

#nombre d'epoch
N=10000

#données test sur le fonction OU
x=[[0,0],[0,1],[1,0],[1,1]]
y=[0,1,1,1]

def sigmoide (x):
    return 1/(1+np.exp(-x))

def cout (a,y):
    return (a-y)**2

def neurone (x,y):
    #initialisation :
    w1,w2=np.random.randn(),np.random.randn()
    b=0
    n=0.5
    evolution_cout=[]
    cout_totale=0
    
    for i in range (1,N+1):

        cout_totale=0

        for j in range (len(x)):

            #propagation
            x1,x2=x[j]
            z=x1*w1+x2*w2+b
            a=sigmoide(z)
            cout_totale+=cout(a,y[j])

            #retropropagation et mise à jour des paramètres
            delta=2*(a-y[j])*a*(1-a)
            dw1=delta*x1
            dw2=delta*x2
            db=delta
            w1-=n*dw1
            w2-=n*dw2
            b-=n*db

        if i%500==0 :
            print(i,cout_totale/4)
            evolution_cout.append(cout_totale/4)

    plt.plot([(i+1)*500 for i in range(len(evolution_cout))],evolution_cout)
    plt.show()

    return w1,w2,b

w1,w2,b=neurone(x,y)
for i in range (len(x)):
    print(sigmoide(w1*x[i][0]+w2*x[i][1]+b))
