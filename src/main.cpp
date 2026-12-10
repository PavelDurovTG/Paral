#include "metrics.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <QApplication>
#include <QComboBox>
#include <QDebug>
#include <QDir>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPainter>
#include <QPainterPath>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>
#include <QtConcurrentRun>

namespace {

const std::array<QString, SensorCount> sensorLabels{
    "Температура реактора, °C", "Температура теплоносителя, °C",
    "Давление, бар", "Перепад давления, бар",
    "Расход на входе, м³/мин", "Расход на выходе, м³/мин",
    "Концентрация продукта, кмоль/м³", "Уровень, м"
};
const std::array<QString, KnownClasses+1> faultLabels{
    "Норма", "Утечка", "Отравление катализатора", "Отказ охлаждения", "Скрытый засор"
};

class SensorPlot : public QWidget {
public:
    SensorPlot() { setMinimumSize(420, 230); }

    void reset(const Run &run) {
        run_ = &run;
        count_ = 0;
        update();
    }

    void showSamples(std::size_t count) {
        count_ = count;
        update();
    }

    void setSensor(int sensor) {
        sensor_ = sensor;
        update();
    }

protected:
    void paintEvent(QPaintEvent *) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(rect(), palette().base());
        p.setPen(palette().text().color());
        const QRectF chart = QRectF(rect()).adjusted(72, 36, -22, -39);
        p.drawText(QRectF(0, 0, width(), 30), Qt::AlignCenter, sensorLabels[sensor_]);
        if (!run_ || count_ == 0)
            return;

        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (std::size_t i = 0; i < count_; ++i) {
            const double value = run_->samples[i].sensors[sensor_];
            low = std::min(low, value);
            high = std::max(high, value);
        }
        const double padding = std::max((high-low)*0.10, 0.0001);
        low -= padding;
        high += padding;
        const double first = run_->samples.front().minute;
        const double duration = std::max(run_->samples.back().minute-first, 0.01);
        for (int i = 0; i <= 4; ++i) {
            const double y = chart.bottom()-chart.height()*i/4.;
            p.setPen(palette().mid().color());
            p.drawLine(QPointF(chart.left(), y), QPointF(chart.right(), y));
            p.setPen(palette().text().color());
            p.drawText(QRectF(2, y-9, 64, 18), Qt::AlignRight,
                       QString::number(low+(high-low)*i/4., 'f', 3));
            const double x = chart.left()+chart.width()*i/4.;
            p.drawText(QRectF(x-24, chart.bottom()+6, 48, 20), Qt::AlignCenter,
                       QString::number(first+duration*i/4., 'g', 4));
        }
        p.drawText(QRectF(chart.left(), chart.bottom()+22, chart.width(), 18),
                   Qt::AlignCenter, "Время, мин");

        QPainterPath line;
        for (std::size_t i = 0; i < count_; ++i) {
            const auto &sample = run_->samples[i];
            const QPointF point(chart.left()+chart.width()*(sample.minute-first)/duration,
                                chart.bottom()-chart.height()*(sample.sensors[sensor_]-low)/(high-low));
            if (i == 0)
                line.moveTo(point);
            else
                line.lineTo(point);
        }
        p.setPen(QPen(QColor("#1685a8"), 2));
        p.drawPath(line);
        p.drawEllipse(line.currentPosition(), 2.5, 2.5);
    }

private:
    const Run *run_ = nullptr;
    std::size_t count_ = 0;
    int sensor_ = 0;
};

class Monitor : public QTabWidget {
public:
    Monitor(const std::filesystem::path &dataPath, const std::filesystem::path &modelPath)
        : runs_(loadRuns(dataPath)), models_(modelPath), reference_(0.), art_(0.) {
        for (const auto &run : runs_)
            features_.push_back(models_.prepare(run));
        reference_ = trainArt(runs_, features_, vigilance_);

        auto *replay = new QWidget;
        auto *replayLayout = new QVBoxLayout(replay);
        auto *controls = new QHBoxLayout;
        auto *runBox = new QComboBox;
        auto *sensorBox = new QComboBox;
        auto *reset = new QPushButton("Сначала");
        auto *step = new QPushButton("Один отсчёт");
        start_ = new QPushButton("Пуск");
        controls->addWidget(runBox);
        controls->addWidget(sensorBox, 1);
        controls->addWidget(start_);
        controls->addWidget(step);
        controls->addWidget(reset);
        replayLayout->addLayout(controls);
        for (const auto &label : sensorLabels)
            sensorBox->addItem(label);
        for (int i = 0; i < static_cast<int>(runs_.size()); ++i) {
            if (runs_[i].split == "test")
                runBox->addItem(QString("Прогон %1 · %2").arg(runs_[i].id)
                                .arg(faultLabels.at(runs_[i].fault)), i);
        }
        if (!runBox->count())
            throw std::runtime_error("No test runs");

        plot_ = new SensorPlot;
        replayLayout->addWidget(plot_, 1);
        status_ = new QLabel;
        replayLayout->addWidget(status_);
        results_[0] = new QLabel;
        results_[1] = new QLabel;
        results_[2] = new QLabel;
        for (auto *label : results_)
            replayLayout->addWidget(label);
        addTab(replay, "Мониторинг");

        auto *metrics = new QWidget;
        auto *metricsLayout = new QVBoxLayout(metrics);
        auto *benchmark = new QPushButton("Сравнить модели на тестовых прогонах");
        benchmark->setObjectName("benchmark");
        auto *report = new QPlainTextEdit;
        report->setReadOnly(true);
        metricsLayout->addWidget(benchmark);
        metricsLayout->addWidget(report, 1);
        addTab(metrics, "Метрики и OpenMP");

        timer_.setInterval(100);
        connect(&timer_, &QTimer::timeout, this, [this] { tick(); });
        connect(start_, &QPushButton::clicked, this, [this] {
            if (timer_.isActive()) {
                pause();
            } else {
                if (position_ == runs_[run_].samples.size())
                    select(run_);
                timer_.start();
                start_->setText("Пауза");
            }
        });
        connect(step, &QPushButton::clicked, this, [this] { pause(); tick(); });
        connect(reset, &QPushButton::clicked, this, [this] { select(run_); });
        connect(runBox, &QComboBox::currentIndexChanged, this, [this, runBox](int) {
            select(runBox->currentData().toInt());
        });
        connect(sensorBox, &QComboBox::currentIndexChanged, plot_, &SensorPlot::setSensor);
        connect(benchmark, &QPushButton::clicked, this, [this, benchmark, report, step] {
            pause();
            start_->setEnabled(false);
            step->setEnabled(false);
            benchmark->setEnabled(false);
            report->setPlainText("Выполняются замеры…");
            evaluation_.setFuture(QtConcurrent::run([this] {
                std::ostringstream result;
                try {
                    evaluate(runs_, features_, models_, reference_, vigilance_, result);
                } catch (const std::exception &error) {
                    result << "Ошибка тестирования — " << error.what();
                }
                return QString::fromStdString(result.str());
            }));
        });
        connect(&evaluation_, &QFutureWatcher<QString>::finished, this, [this, benchmark, report, step] {
            report->setPlainText(evaluation_.result());
            benchmark->setEnabled(true);
            start_->setEnabled(true);
            step->setEnabled(true);
        });

        select(runBox->currentData().toInt());
        setWindowTitle("Диагностика технологического процесса");
        resize(900, 520);
    }

    ~Monitor() override {
        if (evaluation_.isRunning())
            evaluation_.waitForFinished();
    }

    void smokeCheck() {
        tick();
        connect(&evaluation_, &QFutureWatcher<QString>::finished, this, [this] {
            const auto result = evaluation_.result();
            qInfo().noquote() << result;
            QCoreApplication::exit(result.contains("Решения совпали") ? 0 : 1);
        });
        setCurrentIndex(1);
        findChild<QPushButton *>("benchmark")->click();
    }

private:
    void pause() {
        timer_.stop();
        start_->setText("Пуск");
    }

    void select(int run) {
        pause();
        run_ = run;
        position_ = 0;
        art_ = reference_;
        plot_->reset(runs_[run_]);
        tick();
    }

    void tick() {
        const auto &samples = runs_[run_].samples;
        if (position_ == samples.size()) {
            pause();
            return;
        }
        const auto &sample = samples[position_];
        const auto &input = features_[run_][position_++];
        const auto mlp = models_.mlp().predict(input);
        const auto art = art_.observe(input);
        const auto distance = models_.mahalanobis().predict(input);
        plot_->showSamples(position_);
        status_->setText(QString("Время %1 мин · Разметка сценария: %2")
                         .arg(sample.minute).arg(faultLabels[sample.label]));
        setResult(0, QString("MLP · %1 (%2%)")
                  .arg(faultLabels[mlp.id]).arg(100*mlp.score, 0, 'f', 1), mlp.alarm);
        setResult(1, QString("ART-2 · Категория %1 · %2").arg(art.id+1)
                  .arg(art.created ? "создана новая категория" :
                       art.alarm ? "новый режим" : "знакомый режим"), art.alarm);
        setResult(2, QString("Махаланобис · %1 / порог %2 · %3")
                  .arg(distance.score, 0, 'f', 2).arg(models_.mahalanobis().threshold(), 0, 'f', 2)
                  .arg(distance.alarm ? "отклонение от нормы" : "норма"), distance.alarm);
    }

    void setResult(int row, const QString &value, bool alarm) {
        results_[row]->setText(value);
        results_[row]->setStyleSheet(alarm ? "font-weight: bold; color: #d2691e" : "");
    }

    std::vector<Run> runs_;
    Models models_;
    PreparedRuns features_;
    double vigilance_ = 0.;
    Art2 reference_, art_;
    int run_ = 0;
    std::size_t position_ = 0;
    QTimer timer_;
    QFutureWatcher<QString> evaluation_;
    SensorPlot *plot_;
    QLabel *status_;
    QPushButton *start_;
    std::array<QLabel *, ModelCount> results_;
};

}

int main(int argc, char **argv) {
    QApplication app(argc, argv);
    auto args = app.arguments();
    const bool smoke = args.removeAll("--smoke") != 0;
    if (smoke)
        qInfo("Qt запущен");
    const auto inputPath = [&args](int index, const QString &relative) {
        const auto fallback = QDir(QCoreApplication::applicationDirPath()).filePath("../" + relative);
        const auto path = args.value(index, QFileInfo::exists(relative) ? relative : fallback);
        return std::filesystem::u8path(QDir::cleanPath(path).toUtf8().constData());
    };
    try {
        Monitor monitor(inputPath(1, "data/reactor.sqlite"), inputPath(2, "runs/models.txt"));
        monitor.show();
        if (smoke) {
            qInfo("Мониторинг загружен");
            QTimer::singleShot(100, &monitor, &Monitor::smokeCheck);
        }
        return app.exec();
    } catch (const std::exception &error) {
        if (smoke)
            qCritical("%s", error.what());
        else
            QMessageBox::critical(nullptr, "Ошибка запуска", QString::fromUtf8(error.what()));
        return 1;
    }
}
