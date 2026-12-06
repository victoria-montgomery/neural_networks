# Load MNIST dataset
mnist <- read.csv("mnist_train.csv")
str(mnist)

#Separate features (pixels) and target (labels)
labels <- mnist[,1]
pixels <- mnist[,-1]

# Normalize the pixel values (scale 0-255 to 0-1)
pixels <- pixels / 255

# Combine normalized pixel values with labels
mnist_norm <- data.frame(label = labels, pixels)

# Split data into training and testing sets (70/30 split)
set.seed(20)
training_index <- createDataPartition(mnist_norm$label, p = 0.7, list = FALSE)
training_data <- mnist_norm[training_index, ]
testing_data <- mnist_norm[-training_index, ]

# Sample 5,000 training and testing 
set.seed(40)

training_small <- training_data[sample(1:nrow(training_data), 5000), ]
testing_small <- testing_data[sample(1:nrow(testing_data), 5000), ]

# Smaller training set
x_train <- as.matrix(training_small[, -1])
y_train <- class.ind(as.factor(training_small$label))

# Smaller testing set
x_test <- as.matrix(testing_small[, -1])
y_test <- testing_small$label

# Train models with different architectures
results <- data.frame(
  Hidden_Units = integer(),
  Epochs = integer(),
  Training_Time = numeric(),
  Prediction_Time = numeric(),
  Accuracy = numeric(),
  Architecture = character(),
  stringsAsFactors = FALSE
)

hidden <- 16
epochs <- 50

cat('Training model:', hidden, "hidden units", epochs, "epochs\n")
 
# Training time 
 start_time <- Sys.time()
  
neural_model <- nnet(
    x_train,
    y_train,
    size = hidden,
    maxit = epochs, 
    decay = 0.001, 
    softmax = TRUE, 
    trace = FALSE,
    MaxNWts = 100000
  )
  
  end_train <- Sys.time()
  
  training_time <- as.numeric(
    difftime(end_time, start_time, units = "secs")
  )
  
  # Predictions
  start_pred <- Sys.time()
  
  predictions <- predict(
    neural_model, 
    x_test,
    type = "raw"
  )
  
  end_pred <- Sys.time()
 
  prediction_time <- as.numeric(
    difftime(end_pred, start_pred, units = "secs")
  )
  
  # Convert probabilities to digit labels
  predicted_class <- max.col(predictions) - 1
  
  # Calculate accuracy
  accuracy <- mean(predicted_class == y_test)
  
  # Store results
  results <- rbind(
    results, 
    data.frame(
      Hidden_Units = hidden, 
      Epochs = epochs, 
      Training_Time = training_time,
      Predtiction_Time = prediction_time,
      Accuracy = accuracy,
      Architecture = paste(
        "1 hidden layer,", hidden,
        "units; decay=0.001; softmax=TRUE"
      )
    )
  )


# Display model results
results

# Confusion matrix
confusionMatrix(factor(predicted_class), factor(y_test))

# Summary report table
summary_table <- data.frame(
  Accuracy = round(results$Accuracy, 4), 
  Training_Time_sec = round(results$Training_Time, 3),
  Prediction_Time_sec = round(results$Predtiction_Time, 3),
  Architecture = paste(
    "1 hidden layer,",
    results$Hidden_Units,
    "hidden units,",
    results$Epochs,
    "epochs"
  )
)
summary_table

# Summary reflections:
#Initially tried to run model using all 60,0000 observations in the dataset. To reduce computation time, a smaller subset of 5,000 observations was used to run model.
#Initially used a 1,000 for maximum number of weights but received an error showing that the network requires 12,730 weights. I adjusted the maximum number of weights to 100,000.
#I would improve the performance by adjusting the number of epochs. 