import numpy as np

class NN:

  def __init__(self,n_features,n_classes,n_hidden):

    self.featureCount = n_features # of features
    self.classCount = n_classes # of classes (# of neurons in output layer)
    self.hiddenLayerCount = n_hidden # of neurons in hidden layers
  
    self.W1 = 0.01*np.random.randn(self.featureCount,self.hiddenLayerCount) #weight matrix of dimension (featureCount x hiddenLayerCount) from input to hidden layer
    self.b1 = np.zeros((1,self.hiddenLayerCount)) #bias matrix of dimension (1 x hiddenLayerCount) for input layer and hidden layer
    self.W2 = 0.01*np.random.randn(self.hiddenLayerCount,self.classCount) #weight matrix of dimension (hiddenLayerCount x classCount) from hidden layer to output layer 
    self.b2 = np.zeros((1,self.classCount)) #bias matrix of dimension (1 x classCount) from hidden layer to output layer

  def forward_prop(self, dataMatrix):

    z1 = np.dot(dataMatrix,self.W1) + self.b1 #multiply W1 with values of dataMatrix, adding b1 terms
    a1 = np.maximum(0,z1) #activation function ReLu to logits -> a1
    z2 = np.dot(a1,self.W2)+self.b2 #multiply activated function a1 with W2, adding b2
    a2 = np.exp(z2) #acivation function softmax to logits2 -> a2
    a2 = a2/np.sum(a2,axis=1,keepdims=True)

    return a1, a2

  def ce_loss(self,trueLabel,predictedLabelProb):
    num_examples = trueLabel.shape[0]

    sigma = -np.log(predictedLabelProb[range(num_examples),trueLabel]) #find individual loss
    avgloss = np.sum(sigma)/num_examples #divide individual loss by total number of terms to yield loss average

    return avgloss
  
  def backward_prop(self,data,labels,a1,a2):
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
  
  def fit(self,datapoints,labels,reg,epochs,eta):
    num_examples = datapoints.shape[0]

    for i in range(epochs):

      a1,a2 = self.forward_prop(datapoints)
      loss = self.ce_loss(labels,a2)
      reg_loss = 0.5*reg*np.sum(self.W1*self.W1) + 0.5*reg*np.sum(self.W2*self.W2)
      total_loss=loss+reg_loss

      if i % 1000 == 0:
                print("iteration %d: loss %f" % (i, total_loss))

      dW1, db1, dW2, db2  = self.backward_prop(datapoints,labels,a1,a2)

      dW2 += reg * self.W2
      dW1 += reg * self.W1

      self.W1+= -eta*dW1
      self.W2+= -eta*dW2
      self.b1+= -eta*db1
      self.b2+= -eta*db2

  def predict(self,datapoints):

    _,y_pred=self.forward_prop(datapoints) # doing foward prop
    y_pred=np.argmax(y_pred,axis=1) # converting the  class probabilities into class labels
    
    return y_pred