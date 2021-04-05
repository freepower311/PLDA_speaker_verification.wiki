### score (w, F1, F2)
Implementation of the formula (1)

<img src="http://www.sciweavers.org/tex2img.php?eq=S%3D2%20%5CPhi%20_e%5ET%20%20%5CLambda%20%20%5CPhi%20_t%20%2B%20%28%28%5CPhi%20_e%5ET%20%20%5CGamma%20%29%20%20%5Ccirc%20%5CPhi%20_e%5ET%2911%5ET%20%2B%2011%5ET%28%5CPhi%20_t%20%5Ccirc%20%28%5CGamma%5CPhi%20_t%29%29%20%2B%20%5CPhi%20_e%5ETc1%5ET%20%2B%201c%5ET%20%5CPhi%20_t%20%2B%20k11%5ET&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="S=2 \Phi _e^T  \Lambda  \Phi _t + ((\Phi _e^T  \Gamma )  \circ \Phi _e^T)11^T + 11^T(\Phi _t \circ (\Gamma\Phi _t)) + \Phi _e^Tc1^T + 1c^T \Phi _t + k11^T" width="590" height="26" /> &nbsp;&nbsp;&nbsp;&nbsp; (1)



<img src="http://www.sciweavers.org/tex2img.php?eq=%5Ccirc&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="\circ" width="11" height="10" /> denotes the Hadamard product

where w is a vector of classifier parameters, F1 and F2 are matrices Φ_e and Φ_t containing sets of i-vectors, returns a matrix of similarity estimates between Φ_e and Φ_t by columns.

### sigmoid(x)
a numerically stable sigmoid function, where x is any vector. Returns σ(x).

calc_metrics(targets_scores, imposter_scores) Calculating classification quality metrics, returns FRR, FAR, and EER. Takes as input vectors containing similarity scores obtained by the classifier, where targets_scores includes those for which y = +1, and imposter_scores, respectively, for y = -1.

### risk_logistic (w, F, Y, lmb)
implementation of formulas (26), (27), (30) and (34)

<img src="http://www.sciweavers.org/tex2img.php?eq=E%28w%29%3D%20%5Csum_a%5Eb%20%20%5Calpha_n%20E_L_R%20%28y_n%20s_n%29%20%2B%20%20%5Clambda%20%2F2%20%20%5C%7C%20w%20%5C%7C%20%5E2&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="E(w)= \sum_a^b  \alpha_n E_L_R (y_n s_n) +  \lambda /2  \| w \| ^2" width="281" height="50" />, &nbsp;&nbsp;&nbsp;&nbsp; (26)

<img src="http://www.sciweavers.org/tex2img.php?eq=E_L_R%28ys%29%3D%20log%281%20%2B%20exp%28-ys%29%29&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="E_L_R(ys)= log(1 + exp(-ys))" width="239" height="19" />, &nbsp;&nbsp;&nbsp;&nbsp; (27)

<img src="http://www.sciweavers.org/tex2img.php?eq=%5Cfrac%7B%5Cpartial%20E%28y_ns_n%29%7D%7B%5Cpartial%20s_n%7D%20%3D%20-y%20%5Csigma%20%28-ys%29&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="\frac{\partial E(y_ns_n)}{\partial s_n} = -y \sigma (-ys)" width="181" height="46" />, &nbsp;&nbsp;&nbsp;&nbsp; (30)

<img src="http://www.sciweavers.org/tex2img.php?eq=%20%5Cnabla%20E%28w%29%20%3D%20%20%5Cbegin%7Bbmatrix%7D%5Cnabla_%20%5CLambda%20L%20%20%20%5C%5C%20%5Cnabla_%20%20%5CGamma%20%20L%20%20%5C%5C%20%5Cnabla_c%20%20L%20%5C%5C%20%5Cnabla_k%20L%20%5Cend%7Bbmatrix%7D%20%3D%20%5Cbegin%7Bbmatrix%7D%202%20%20%2A%20vec%28%20%5CPhi%20G%20%20%5CPhi%20%5ET%29%20%20%20%5C%5C%202%20%20%2A%20vec%28%20%5CPhi%20%5B%5CPhi%20%5ET%20%20%5Ccirc%20%28G11%5ET%29%5D%29%20%20%5C%5C%202%20%20%2A%201%5ET%5B%20%5CPhi%20%5Et%20%5Ccirc%20%28G11%5ET%29%5D%20%5C%5C%201%5ET%20G1%20%5Cend%7Bbmatrix%7D%20%2B%20%20%5Clambda%20w&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt=" \nabla E(w) =  \begin{bmatrix}\nabla_ \Lambda L   \\ \nabla_  \Gamma  L  \\ \nabla_c  L \\ \nabla_k L \end{bmatrix} = \begin{bmatrix} 2  * vec( \Phi G  \Phi ^T)   \\ 2  * vec( \Phi [\Phi ^T  \circ (G11^T)])  \\ 2  * 1^T[ \Phi ^t \circ (G11^T)] \\ 1^T G1 \end{bmatrix} +  \lambda w" width="429" height="89" /> &nbsp;&nbsp;&nbsp;&nbsp; (34)

where w is the vector of the classifier parameters, F is the matrix Φ containing the training set of i-vectors, Y is the response matrix, lmb is the regularization coefficient λ. y_ij is either +1 or -1 if the i-th and j-th columns of the matrix Φ belong to one or different people, respectively. The function returns the value and gradient of the logistic regression loss function.

### risk_hinge (w, F, Y, lmb)
Implementation of formulas (26), (28), (31) and (34)

<img src="http://www.sciweavers.org/tex2img.php?eq=E_L_R%28ys%29%20%3D%20max%280%2C%201-%20ys%29&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="E_L_R(ys) = max(0, 1- ys)" width="208" height="19" /> &nbsp;&nbsp;&nbsp;&nbsp; (28)

<img src="http://www.sciweavers.org/tex2img.php?eq=%5Cfrac%7B%5Cpartial%20E%28y_ns_n%29%7D%7B%5Cpartial%20s_n%7D%20%3D%20%5Cbegin%7Bcases%7D0%20%26%20ys%20%20%5Cgeq%20%201%5C%5C-y%20%26%20otherwise%5Cend%7Bcases%7D&bc=White&fc=Black&im=jpg&fs=12&ff=arev&edit=0" align="center" border="0" alt="\frac{\partial E(y_ns_n)}{\partial s_n} = \begin{cases}0 & ys  \geq  1\\-y & otherwise\end{cases}" width="240" height="50" /> &nbsp;&nbsp;&nbsp;&nbsp; (31)

where w is the vector of the classifier parameters, F is the matrix Φ containing the training set of i-vectors, Y is the response matrix, and lmb is the regularization coefficient λ. The function returns the value and gradient of the hinge loss function.