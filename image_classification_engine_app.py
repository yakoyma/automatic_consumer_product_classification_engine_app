"""
===============================================================================
Classification Project: Automatic Consumer Product Classification Engine 
Application
===============================================================================
"""
# Standard library
import platform

# Other libraries
import ultralytics
import gradio as gr


from ultralytics import YOLO
from gradio import Interface, Image, Textbox


# Display versions of platforms and packages
print('\nPython: {}'.format(platform.python_version()))
print('Ultralytics: {}'.format(ultralytics.__version__))
print('Gradio: {}'.format(gr.__version__))



def get_image_class(image_path):
    """This function loads an image and a pre-trained model, then predicts
    the image’s class.

    Args:
        image_path (str): the path to the user's image

    Returns:
        response (str): the text to be displayed to the user
    """

    try:

        if image_path is not None:

            # Load the pre-trained model
            model = YOLO(model='models/model.pt', task='classify')

            # Make predictions
            predictions = model(image_path)
            for prediction in predictions:
                best_result = prediction.probs.top1
                response = prediction.names[best_result]
        else:
            response = 'No image has been uploaded. Please upload an image.'

    except Exception as error:
        response = f'The following error occurred: {error}'
    return response



# Instantiate the app
app = Interface(
    fn=get_image_class,
    inputs=Image(type='filepath', label='Please upload an image'),
    outputs=Textbox(label='Here is the class of the loaded image'),
    title='Automatic Consumer Product Classification Engine Application'
)



if __name__ == '__main__':
    app.launch()
