from tensorflow.keras import metrics
from tensorflow import keras

def experiment_orchestrator(epochs, 
                            model, 
                            loss_fn, 
                            lr_schedule,
                            early_stopping,
                            checkpoint_callback, 
                            train_dataset, 
                            val_dataset):
    """
    Orchestrates the training of the model by compiling it with the specified loss function and metrics,
    and then fitting it to the training dataset while validating on the validation dataset.

    Prameters:
    ----------
    epochs : int
        Number of epochs to train the model.
    model : keras.Model
        The model to be trained.
    loss_fn : function
        The loss function to be used for training.
    lr_schedule : keras.optimizers.schedules.LearningRateSchedule | float
        Learning rate schedule or initial learning rate. Optionally a static learning rate can be passed.
    early_stopping : keras.callbacks.Callback
        Callback to stop training when a monitored metric has stopped improving.
    checkpoint_callback : keras.callbacks.Callback
        Callback to save the model after every epoch.
    train_dataset : tf.data.Dataset
        The training dataset.
    val_dataset : tf.data.Dataset
        The validation dataset.
    """
    ## Create custom metrics for each class (0, 1, 2, etc.)
    
    # Track the recall and precision for each class
    recall_0 = metrics.Recall(class_id=0, name='recall_class_0')
    recall_1 = metrics.Recall(class_id=1, name='recall_class_1')
    recall_2 = metrics.Recall(class_id=2, name='recall_class_2')
    
    # Track the precision for each class
    precision_0 = metrics.Precision(class_id=0, name='precision_class_0')
    precision_1 = metrics.Precision(class_id=1, name='precision_class_1')
    precision_2 = metrics.Precision(class_id=2, name='precision_class_2')
    
    # Compile the model with the specified loss function and metrics
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=loss_fn,
        metrics=[
            keras.metrics.CategoricalAccuracy(),
            recall_0, recall_1, recall_2,  # Add recalls for each class
            precision_0, precision_1, precision_2  # Add precision for each class
        ],
    )

    # Train the model
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=[early_stopping,checkpoint_callback]
    )
    return model, history 
