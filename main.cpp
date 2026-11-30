#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "cpu_bench.hpp"
#include "gpu_bench.hpp"
#include "topology.hpp"

static std::vector<int> load_matrix_sizes(const std::string& filename) {
  std::vector<int> sizes;
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "[WARN] Не удалось открыть " << filename
              << ". Используются базовые размеры.\n";
    return {32, 64, 128, 256, 512, 1024, 2048, 4096};
  }

  std::string line;
  while (std::getline(file, line)) {
    size_t comment_pos = line.find('#');
    if (comment_pos != std::string::npos) {
      line = line.substr(0, comment_pos);
    }
    std::stringstream ss(line);
    int n = 0;
    if (ss >> n && n > 0) {
      sizes.push_back(n);
    }
  }
  return sizes;
}

static int read_int(const std::string& prompt) {
  int value;
  while (true) {
    std::cout << prompt;
    if (std::cin >> value) {
      std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
      return value;
    }
    std::cin.clear();
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::cout << "[Ошибка] Введите корректное целое число.\n";
  }
}

static void print_table_header() {
  std::cout << "\n" << std::string(74, '=') << "\n";
  std::cout << std::left << std::setw(10) << "Size" << std::setw(28) << "Mode"
            << std::setw(10) << "Threads" << std::setw(14) << "Time (ms)"
            << std::setw(12) << "GFLOPS" << "\n";
  std::cout << std::string(74, '-') << "\n";
}

static void print_result_row(int n, const std::string& mode,
                             const std::string& threads,
                             const BenchResult& res) {
  std::cout << std::left << std::setw(10) << n << std::setw(28) << mode
            << std::setw(10) << threads << std::setw(14) << std::fixed
            << std::setprecision(4) << res.elapsed_ms << std::setw(12)
            << std::fixed << std::setprecision(2) << res.gflops << "\n";
}

static void print_system_info(const CpuTopology& topo,
                              const GpuBenchmark& gpu_bench,
                              const std::vector<int>& sizes) {
  std::cout << "\n+------------------------------------------------------------"
               "------+\n";
  std::cout << "|                 ПАРАМЕТРЫ СИСТЕМЫ И КОНФИГУРАЦИЯ             "
               "    |\n";
  std::cout << "+--------------------------------------------------------------"
               "----+\n";
  std::cout << "  [CPU] Логических потоков:  " << topo.total_logical_cpus
            << "\n";
  std::cout << "  [CPU] Физических ядер:     " << topo.cores.size() << "\n";

  if (!topo.cores.empty()) {
    std::cout << "  [CPU] Выделенное ядро:     CoreID " << topo.cores[0].core_id
              << " (CPUs: ";
    for (size_t i = 0; i < topo.cores[0].logical_cpus.size(); ++i) {
      std::cout << topo.cores[0].logical_cpus[i]
                << (i + 1 < topo.cores[0].logical_cpus.size() ? ", " : "");
    }
    std::cout << ")\n";
  }

  std::cout << "  [CPU] Режимы потоков:      "
            << "M1=" << topo.get_mode1_cpus().size()
            << ", M2=" << topo.get_mode2_cpus().size()
            << ", M3=" << topo.get_mode3_cpus().size()
            << ", M4=" << topo.get_mode4_cpus().size() << "\n";

  if (gpu_bench.available) {
    std::cout << "  [iGPU] OpenCL устройство:  " << gpu_bench.device_name
              << "\n";
  } else {
    std::cout
        << "  [iGPU] OpenCL устройство:  Не найдено (Режим 5 недоступен)\n";
  }

  std::cout << "  [CFG] Размеры матриц (" << sizes.size() << "): ";
  for (size_t i = 0; i < sizes.size(); ++i) {
    std::cout << sizes[i] << (i + 1 < sizes.size() ? ", " : "");
  }
  std::cout << "\n+------------------------------------------------------------"
               "------+\n";
}

static void run_all_modes_for_size(int n, const CpuTopology& topo,
                                   GpuBenchmark& gpu_bench,
                                   std::ofstream* csv = nullptr) {
  auto mode1_cpus = topo.get_mode1_cpus();
  auto mode2_cpus = topo.get_mode2_cpus();
  auto mode3_cpus = topo.get_mode3_cpus();
  auto mode4_cpus = topo.get_mode4_cpus();

  auto run_cpu = [&](const std::string& name, const std::vector<int>& cpus) {
    BenchResult res = CpuBenchmark::run(n, cpus);
    print_result_row(n, name, std::to_string(cpus.size()), res);
    if (csv) {
      *csv << n << "," << name << "," << cpus.size() << "," << res.elapsed_ms
           << "," << res.gflops << "\n";
    }
  };

  run_cpu("Single-Core (SMT OFF)", mode1_cpus);
  run_cpu("Single-Core (SMT ON)", mode2_cpus);
  run_cpu("Multi-Core (SMT OFF)", mode3_cpus);
  run_cpu("Multi-Core (SMT ON)", mode4_cpus);

  if (gpu_bench.available) {
    BenchResult res = gpu_bench.run(n);
    print_result_row(n, "iGPU Compute (OpenCL)", "GPU", res);
    if (csv) {
      *csv << n << ",iGPU Compute (OpenCL),GPU," << res.elapsed_ms << ","
           << res.gflops << "\n";
    }
  }

  if (csv) csv->flush();
  std::cout << std::string(74, '-') << "\n";
}

static void run_full_benchmark(const CpuTopology& topo, GpuBenchmark& gpu_bench,
                               const std::vector<int>& sizes) {
  const std::string csv_filename = "benchmark_results.csv";
  std::ofstream csv(csv_filename);
  csv << "MatrixSize,Mode,Threads,Time_ms,GFLOPS\n";

  std::cout << "\n[INFO] Запуск полного тестирования (" << sizes.size()
            << " размеров)...\n";
  print_table_header();

  for (int n : sizes) {
    run_all_modes_for_size(n, topo, gpu_bench, &csv);
  }

  csv.close();
  std::cout << "[OK] Бенчмарк завершен. Результаты сохранены в: "
            << csv_filename << "\n";
}

static void run_custom_test(const CpuTopology& topo, GpuBenchmark& gpu_bench) {
  int n = read_int("\nВведите размер матрицы N (например, 512): ");
  if (n <= 0) {
    std::cout << "[Ошибка] Размер должен быть больше 0.\n";
    return;
  }

  std::cout << "\nВыберите режим тестирования:\n";
  std::cout << "  1. Single-Core (SMT OFF)\n";
  std::cout << "  2. Single-Core (SMT ON)\n";
  std::cout << "  3. Multi-Core  (SMT OFF)\n";
  std::cout << "  4. Multi-Core  (SMT ON)\n";
  std::cout << "  5. iGPU Compute (OpenCL)\n";
  std::cout << "  6. Все доступные режимы\n";

  int mode = read_int("Ваш выбор [1-6]: ");
  print_table_header();

  switch (mode) {
    case 1: {
      auto cpus = topo.get_mode1_cpus();
      print_result_row(n, "Single-Core (SMT OFF)", std::to_string(cpus.size()),
                       CpuBenchmark::run(n, cpus));
      break;
    }
    case 2: {
      auto cpus = topo.get_mode2_cpus();
      print_result_row(n, "Single-Core (SMT ON)", std::to_string(cpus.size()),
                       CpuBenchmark::run(n, cpus));
      break;
    }
    case 3: {
      auto cpus = topo.get_mode3_cpus();
      print_result_row(n, "Multi-Core (SMT OFF)", std::to_string(cpus.size()),
                       CpuBenchmark::run(n, cpus));
      break;
    }
    case 4: {
      auto cpus = topo.get_mode4_cpus();
      print_result_row(n, "Multi-Core (SMT ON)", std::to_string(cpus.size()),
                       CpuBenchmark::run(n, cpus));
      break;
    }
    case 5: {
      if (!gpu_bench.available) {
        std::cout << "[WARN] OpenCL GPU недоступен на этой системе.\n";
      } else {
        print_result_row(n, "iGPU Compute (OpenCL)", "GPU", gpu_bench.run(n));
      }
      break;
    }
    case 6:
      run_all_modes_for_size(n, topo, gpu_bench, nullptr);
      return;
    default:
      std::cout << "[Ошибка] Неизвестный режим.\n";
      return;
  }
  std::cout << std::string(74, '-') << "\n";
}

static void print_menu() {
  std::cout << "\n+------------------------------------------------------------"
               "------+\n";
  std::cout << "|         CPU & iGPU MATRIX MULTIPLICATION BENCHMARK v1.0      "
               "    |\n";
  std::cout << "+--------------------------------------------------------------"
               "----+\n";
  std::cout << "|  [1] Запустить полный бенчмарк (все размеры -> CSV)          "
               "    |\n";
  std::cout << "|  [2] Выборочный тест (свой размер матрицы и режим)           "
               "    |\n";
  std::cout << "|  [3] Показать параметры системы и конфигурацию               "
               "    |\n";
  std::cout << "|  [4] Перезагрузить список размеров из sizes.cfg              "
               "    |\n";
  std::cout << "|  [0] Выход из программы                                      "
               "    |\n";
  std::cout << "+--------------------------------------------------------------"
               "----+\n";
}

int main() {
  CpuTopology topo = CpuTopology::detect();
  GpuBenchmark gpu_bench;
  std::vector<int> sizes = load_matrix_sizes("sizes.cfg");

  bool running = true;
  while (running) {
    print_menu();
    int choice = read_int("Выберите действие [0-4]: ");

    switch (choice) {
      case 1:
        run_full_benchmark(topo, gpu_bench, sizes);
        break;
      case 2:
        run_custom_test(topo, gpu_bench);
        break;
      case 3:
        print_system_info(topo, gpu_bench, sizes);
        break;
      case 4:
        sizes = load_matrix_sizes("sizes.cfg");
        std::cout << "[OK] Конфигурация обновлена. Загружено размеров: "
                  << sizes.size() << "\n";
        break;
      case 0:
        std::cout << "\nЗавершение работы программы. До свидания!\n";
        running = false;
        break;
      default:
        std::cout << "[Ошибка] Пункт меню не найден. Выберите от 0 до 4.\n";
        break;
    }
  }

  return 0;
}