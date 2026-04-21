import numpy as np

class NN:

  def __init__(self,n_features,n_classes,n_hidden1,n_hidden2):

    self.featureCount = n_features # of features
    #self.classCount = n_classes # of classes (# of neurons in output layer)
    self.classCount = 1 #preset for sigmoid function
    self.hiddenLayer1Count = n_hidden1 # of neurons in hidden layer 1
    self.hiddenLayer2Count = n_hidden2 # of neurons in hidden layer 2



    #Input to hidden layer 1
    self.W1 = 0.01*np.random.randn(self.featureCount,self.hiddenLayer1Count) #weight matrix of dimension (featureCount x hiddenLayerCount) from input to hidden layer
    self.b1 = np.zeros((1,self.hiddenLayer1Count)) #bias matrix of dimension (1 x hiddenLayerCount) for input layer and hidden layer

    #hidden layer 1 to hidden layer 2
    self.W2 = 0.01*np.random.randn(self.hiddenLayer1Count,self.hiddenLayer2Count) #weight matrix of dimension (hiddenLayerCount x classCount) from hidden layer to output layer 
    self.b2 = np.zeros((1,self.hiddenLayer2Count)) #bias matrix of dimension (1 x classCount) from hidden layer to output layer

    #hidden layer 2 to output
    self.W3 = 0.01*np.random.randn(self.hiddenLayer2Count,self.classCount)
    self.b3 = np.zeros((1,self.classCount))

  def forward_prop(self, dataMatrix):

    #Input to hidden layer 1
    z1 = np.dot(dataMatrix,self.W1) + self.b1 #multiply W1 with values of dataMatrix, adding b1 terms
    a1 = np.maximum(0.01*z1,z1) #leaky ReLu

    #hidden layer 1 to hidden layer 2
    z2 = np.dot(a1,self.W2)+self.b2 #multiply activated function a1 with W2, adding b2
    a2 = np.maximum(0.01*z2,z2) #leaky ReLu

    #hidden layer 2 to output
    z3 = np.dot(a2,self.W3)+self.b3 #same thing but with W3 and b3
    a3 = 1/(1 + np.exp(-z3)) #sigmoid

    return a1, a2, a3

  def ce_loss(self,trueLabel,predicted):
    num_examples = trueLabel.shape[0]

    sigma = -np.log(predicted[range(num_examples),trueLabel]) #find individual loss
    avgloss = np.sum(sigma)/num_examples #divide individual loss by total number of terms to yield loss average

    return avgloss
  
  def simple_loss(self,actual,theoretical):
    loss = theoretical-actual #return 0 for perfect prediction

    return loss
  
  def multiclass_backward_prop(self,data,labels,a1,a2):
    num_examples = labels.shape[0]

    dZ2 = a2.copy() # copying the activated logits into dZ2 variable
    dZ2[range(num_examples),labels] -= 1 # find the loss (prediction minus reality)
    dZ2 /= num_examples # normalizing the gradients

    dW2=np.dot(a1.T,dZ2) #calculate for derivative of loss with respect to W2

    db2=np.sum(dZ2,axis=0,keepdims=True) #derivative of loss with respect to b2

    dA1 = np.dot(dZ2, self.W2.T) #derivative of loss with respect to A1

    dZ1 = dA1.copy()
    dZ1[a1 <= 0] = 0 #derivative of loss with respect to Z1

    dW1 = np.dot(data.T, dZ1) #derivative of loss with respect to W1

    db1 = np.sum(dZ1, axis=0, keepdims=True) #derivative of loss with respect to b1

    return dW1, db1, dW2, db2
  
  def backward_prop(self,data,actual,a1,a2,a3):
    m = data.shape[0]

    #backprop for sigmoid
    dZ3 = self.simple_loss(actual,a3)

    dW3 = np.dot(a2.T,dZ3)

    db3 = np.sum(dZ3,axis=0,keepdims=True)

    #backprop for leaky relu
    dA2 = np.dot(dZ3,self.W3.T)

    dZ2 = dA2.copy()
    alpha = 0.01
    dZ2[a2 <= 0] = dZ2[a2 <= 0]*alpha

    dW2 = np.dot(a1.T,dZ2)

    db2 = np.sum(dZ2,axis=0,keepdims=True) / m

    #backprop for leaky relu
    dA1 = np.dot(dZ2,self.W2.T)

    dZ1 = dA1.copy()
    alpha = 0.01
    dZ1[a1 <= 0] = dZ1[a1 <= 0]*alpha

    dW1 = np.dot(data.T,dZ1)

    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2, dW3, db3
  
  def fit(self,datapoints,actual,reg,epochs,eta,idx):

    for i in range(epochs):

      a1,a2,a3 = self.forward_prop(datapoints)
      loss = np.mean(self.simple_loss(actual, a3)) 
      reg_loss = 0.5*reg*np.sum(self.W1*self.W1) + 0.5*reg*np.sum(self.W2*self.W2) + 0.5*reg*np.sum(self.W3*self.W3)
      total_loss=loss+reg_loss

      if i % 1 == 0:
        print("iteration: ",idx)
        print("total loss ",total_loss)

      dW1, db1, dW2, db2, dW3, db3  = self.backward_prop(datapoints,actual,a1,a2,a3)

      dW3 += reg * self.W3
      dW2 += reg * self.W2
      dW1 += reg * self.W1

      self.W1+= -eta*dW1
      self.W2+= -eta*dW2
      self.W3+= -eta*dW3

      self.b1+= -eta*db1
      self.b2+= -eta*db2
      self.b3+= -eta*db3

  def predict(self,datapoints):

    _,_,y_pred=self.forward_prop(datapoints) # doing foward prop
    
    return y_pred