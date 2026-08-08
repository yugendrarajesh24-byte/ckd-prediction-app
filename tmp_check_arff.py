from io import BytesIO
from utils.file_loader import _load_arff_dataframe

sample = b'@relation test\n@attribute age numeric\n@attribute class {yes,no}\n@data\n25,yes\n30,no\n'
df = _load_arff_dataframe(BytesIO(sample))
print(df.head())
print(df.shape)
