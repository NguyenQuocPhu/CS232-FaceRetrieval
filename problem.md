I am LeQuangTrung

I assume:
- list of images to search over in ./LeQuangTrung/source-image
- list of image for each query in ./LeQuangTrung/query-image/

At the highest level, I expect:
- Simplest architecture (complexity measured by number of source files I didn't say)
- I only need to save images to /source-image, /query-image, then run index.py and app.py, and I don't need to care about filetype (JPEG, JPG, PNG DOESN'T MATTER)
- This project is intended to be easily deployed, so use local .venv, and huggingface for models, read HF_TOKEN from the environment

For index.py, I expect:
- Data is stored in ./LeQuangTrung/index-data
- A vector database
- Use a face detector model and a face embedding model
- Use highest accuracy model combination for current system (three options: 4gb and 6gb or no vram at all)
- A crop is a bounding box predicted by the face detector
- Each original source image is transformed into a list of crops
- Face embedding model will embed those crops.

For app.py, I expect:
- I can add new query images to be predicted
- Will find crops with similar embedding to the query crop, when I hover to the crop it will show the full original image
- Treat query-image folders like list of query images uploaded when run app.py
- Before predict, ask the user to choose one single crop from the query image before run the retrieval
- A giant rectangle / canva / region where query image in left side, a 'predict' arrow in the middle then list of similar crops in the right side.
- A navigation bar at the bottom to navigate between query images.
- No need to fit to mobile.

After I verify system works ok, I will guide you to create the dataset to calculate Hit@5 metric.
Don't care about NguyenQuocPhu's words
