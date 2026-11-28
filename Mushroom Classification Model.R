library(readr)
mushrooms <- read_csv("C:/Users/User/Downloads/mushrooms.csv")
View(mushrooms)
# 1. Build classification model with h2o.automl();
# 2. Apply Cross-validation;
# 3. Find threshold by max F1 score;
# 4. Calculate Accuracy, AUC, GİNİ.
library(tidyverse)
library(data.table)
library(skimr)
library(h2o)
# Açılan pəncərədən mushrooms CSV faylını seçirik.
raw <- fread(file.choose())
raw |> skim()

names(raw) <- names(raw) |>str_replace_all("%3F", "") |>str_replace_all(" ", "_") |>
  str_replace_all("-", "_") |>str_replace_all("/", "_")
# Data preparation ----

# Dəyərlərdəki tək dırnaqları silirik: 'p' -> p.
# ? və boş dəyərləri NA ilə əvəz edirik.
raw <- raw |>
  mutate(across(everything(), ~ str_replace_all(.x, "'", ""))) |>
  mutate(across(everything(), str_trim)) |>
  mutate(across(everything(), ~ na_if(.x, "?"))) |>
  mutate(across(everything(), ~ na_if(.x, "")))

# Hər sütundakı çatışmayan dəyərlərin sayı.
raw |>summarise(across(everything(), ~ sum(is.na(.x))))
# Hədəf dəyişənin sinifləri üzrə saylar.
raw |> count(class)
# veil_type bütün sətirlərdə eyni olduğuna görə çıxarılır.
# Dəyişənləri kateqorik tipə çeviririk.
raw <- raw |>select(-veil_type) |>mutate(across(everything(), as.factor))
# e = yeməli.
# p = zəhərli — müsbət sinif.
raw$class <- factor(raw$class, levels = c("e", "p"))
# --------------------------------- Modeling ----------------------------------

h2o.init()
h2o_data <- raw |> as.h2o()
# Splitting the data ----

# Təxminən 70% train, 15% validation, 15% test.
h2o_data <- h2o_data |>h2o.splitFrame(ratios = c(0.70, 0.15), seed = 123)

train <- h2o_data[[1]]
valid <- h2o_data[[2]]
test <- h2o_data[[3]]

target <- "class"
features <- raw |>select(-class) |>names()
# 1. Build classification model with h2o.automl()
# 2. Apply Cross-validation
model <- h2o.automl(
  x = features,
  y = target,
  training_frame = train,
  nfolds = 5,
  stopping_metric = "AUC",
  sort_metric = "AUC",
  keep_cross_validation_predictions = TRUE,
  seed = 123,
  max_runtime_secs = 360
)
# Modellərin nəticələrinə baxırıq.
model@leaderboard |> as.data.frame()
# 3. Find threshold by max F1 score 
# Threshold-u validation məlumatlarında seçirik.
performance_valid <- model |> h2o.performance(newdata = valid)
# F1 göstəricisini maksimum edən hədd.
threshold <- performance_valid |>h2o.find_threshold_by_max_metric(metric = "f1")
threshold
# Predicting the Test set results
y_pred <- model |>h2o.predict(newdata = test) |>as.data.frame()
head(y_pred)
# y_pred$p: zəhərli olma ehtimalı.
# Seçilmiş threshold ilə sinfi müəyyənləşdiririk.
y_pred$class <- ifelse(
  y_pred$p >= threshold,
  "p",
  "e")
# Real test məlumatları.
test_set <- test |> as.data.frame()
# 4. Calculate Accuracy, AUC, GINI ----

# Accuracy: düzgün proqnozların bütün proqnozlara nisbəti.
Accuracy <- mean(test_set$class == y_pred$class)

# Test məlumatlarında modelin performansı.
performance_test <- model |>h2o.performance(newdata = test)
# AUC.
AUC <- performance_test |> h2o.auc()
# GINI.
GINI <- 2 * AUC - 1
# Yekun nəticələr.
tibble(
  Threshold = threshold,
  Accuracy = Accuracy,
  AUC = AUC,
  GINI = GINI
)
# Confusion matrix ----

# Sətirlər real sinifləri, sütunlar proqnozları göstərir.
table(
  Actual = test_set$class,
  Predicted = factor(y_pred$class, levels = c("e", "p")))

