DATA=[((0,0),0),((0,1),1),((1,0),1),((1,1),1)]

def step(z):
    return 1 if z>0 else 0

def predict(x,w,b):

    z=w[0]*x[0]+x[1]*w[1]+b
    return step(z)

#lr= learning rate
def train(data, lr=1.0, max_epochs=20):
    w=[0.0,0.0]
    b=0.0
    for epoch in range(1, max_epochs+1):
        mistake=0
        for x, t in data:
            y=predict(x,w,b)
            error=t-y
            if error !=0:
                w[0]+=lr*error*x[0]
                w[1]+=lr*error*x[1]
                mistake+=1
        print(f"Epoch: {epoch}: Mistake: {mistake}, w={w}, b={b}")
        if mistake==0:
            break

        return w,b

def test(data,w,b):
    print("\nx1 x2 | target | predicted")
    for x, t in data:
        print(f"{x[0]} | {x[1]} | {t} | {predict(x,w,b)}")

def main():
    w,b=train(DATA)
    print(f"\nLearnined weights: w1={w[0]}, w2={w[1]}, b={b}")
    test(DATA,w,b)

if __name__ == "__main__":
    main()